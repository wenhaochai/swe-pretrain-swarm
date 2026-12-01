"""Delimiter-Aligned Split-Trunk Exact Causal Dynamic Evaluation (`TurnCausalTTT`).

Supports three strictly causal, zero-state-leakage per-window adaptation scopes on Hybrid Copy-GAU+SwiGLU:
  1. `head_only`: adapts `lm_head` only on top of static hidden states `h` (fast baseline).
  2. `last_mlp_head`: runs all layers 0..L-1 GAU attention once (no_grad, full-sequence FA3/Triton),
     then causally adapts the final layer's SwiGLU (`w_gate, w_up, w_down`) + `norm` + `lm_head`
     across delimiter-aligned chunks (ZERO attention recomputation, ZERO KV staleness, ~10-15s across dev).
  3. `top_mlp_o_head`: runs frozen bottom 0..L-K-1 once (no_grad), then causally runs top K layers
     with exact causal KV cache + 9-step vectorized parallel-scan Holo-PPM* state carry, adapting
     `{w_gate, w_up, w_down, w_o}` across all top K layers + `norm` + `lm_head` (~25-45s across dev).

Update rule fixes both `sr-38 #5f4b2b5` (unit-RMS step blowup) and `sr-44 #ef92280` (rare-row lm_head
median-RMS blowup):
  - Trunk matrices: global-tensor RMS normalization + hard per-chunk relative Frobenius trust-region
    (`<= max_step_rel`) + total drift cap (`<= max_total_rel`) + elastic decay `lam` toward base `P_0`.
  - `lm_head`: training-Fisher-floored (`clamp(fisher, min=0.5*mean)`) bounded modulation (`[0.25, 1.5]`)
    + global-RMS normalization + per-row relative norm clip + elastic decay toward `W_0`.
"""
import contextlib
import math
import torch
import torch.nn.functional as F


_CHUNK_ATTN_BACKEND = {}


@contextlib.contextmanager
def _ieee_fp32_ctx(is_cuda: bool):
    """Exact IEEE-754 FP32 matmul context (disables TF32 on CUDA) for chunk-shape invariant causality."""
    if is_cuda:
        prev = torch.backends.cuda.matmul.allow_tf32
        if prev:
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                yield
            finally:
                torch.backends.cuda.matmul.allow_tf32 = True
            return
    yield


def compute_causal_chunks(
    ids_list,
    delim_ids: set,
    c_min: int = 64,
    c_max: int = 512,
    eos_id: int = -1,
):
    """Strictly causal left-to-right chunk boundary detector.

    Closes chunk [a, t+1) right after a delimiter token (`</think>`, `</tool_response>`,
    `</tool_call>`, `<|eot_id|>`) once chunk length >= c_min, or on `eos_id`, or at `c_max`.
    Because boundary decisions at index `t` depend ONLY on `ids[0..t]`, perturbing any
    future token at `cut > t` cannot change any boundary <= `cut` (exact 0.0 causality).
    """
    T = len(ids_list)
    if T == 0:
        return []
    chunks = []
    a = 0
    for t in range(T):
        tok = ids_list[t]
        clen = t - a + 1
        if (
            t == T - 1
            or clen >= c_max
            or (eos_id >= 0 and tok == eos_id)
            or (clen >= c_min and tok in delim_ids)
        ):
            chunks.append((a, t + 1))
            a = t + 1
    return chunks


def build_ttt_delim_set(tok, eos_id: int = -1) -> set:
    """Resolve delimiter token IDs purely from tokenizer special tokens."""
    delims = set()
    if eos_id is not None and int(eos_id) >= 0:
        delims.add(int(eos_id))
    st = getattr(tok, "special_tokens", None)
    if isinstance(st, dict):
        for name in ("</think>", "</tool_response>", "</tool_call>", "<|eot_id|>", "<|eom_id|>"):
            tid = st.get(name)
            if tid is not None and int(tid) >= 0:
                delims.add(int(tid))
    else:
        for name in ("</think>", "</tool_response>", "</tool_call>", "<|eot_id|>", "<|eom_id|>"):
            try:
                tid = tok.token_to_id(name)
                if tid is not None and int(tid) >= 0:
                    delims.add(int(tid))
            except Exception:
                pass
    return delims


def build_ttt_role_table(tok, eos_id: int = -1, bos_id: int = -1) -> dict:
    """Build self-contained special-token & role ID table directly from tokenizer."""

    def _tid(name: str) -> int:
        try:
            v = tok.token_to_id(name)
            return -1 if v is None else int(v)
        except Exception:
            return -1

    def _first_id(word: str) -> int:
        try:
            enc = tok.encode(word)
            ids = enc.ids if hasattr(enc, "ids") else enc
            return int(ids[0]) if ids else -1
        except Exception:
            return -1

    role_first_tok = {}
    for word, code in (("system", 0), ("user", 1), ("assistant", 2), ("tool", 3)):
        fid = _first_id(word)
        if fid >= 0:
            role_first_tok[fid] = code

    return {
        "sh_id": _tid("<|start_header_id|>"),
        "eh_id": _tid("<|end_header_id|>"),
        "eot_id": _tid("<|eot_id|>"),
        "eos_id": int(eos_id),
        "bos_id": int(bos_id),
        "th_open": _tid("<think>"),
        "th_close": _tid("</think>"),
        "tc_open": _tid("<tool_call>"),
        "tc_close": _tid("</tool_call>"),
        "tr_open": _tid("<tool_response>"),
        "tr_close": _tid("</tool_response>"),
        "role_first_tok": role_first_tok,
    }


def compute_ttt_role_weights(ids_list, role_tbl: dict, w_cfg: dict = None):
    """Strictly causal per-position loss weights for TTT targets (predicting ids[t+1] at index t).

    Assigns 0.0 to system prompt & header scaffolding, positive weights to mid-window continuations,
    unseen-repo user/tool_response, think planning blocks, and earlier tool calls.
    Returns float32 list of length T (where entry t weights CE(logits[t], ids[t+1])).
    """
    T = len(ids_list)
    if T == 0:
        return []
    if w_cfg is None:
        w_cfg = {}
    w_sys = float(w_cfg.get("w_sys", 0.0))
    w_cont = float(w_cfg.get("w_cont", 0.65))
    w_user = float(w_cfg.get("w_user", 0.50))
    w_tool = float(w_cfg.get("w_tool", 0.85))
    w_think = float(w_cfg.get("w_think", 1.00))
    w_reply = float(w_cfg.get("w_reply", 0.50))
    w_tc = float(w_cfg.get("w_tc", 1.40))

    sh_id = int(role_tbl.get("sh_id", -1))
    eh_id = int(role_tbl.get("eh_id", -1))
    eot_id = int(role_tbl.get("eot_id", -1))
    eos_id = int(role_tbl.get("eos_id", -1))
    bos_id = int(role_tbl.get("bos_id", -1))
    th_open = int(role_tbl.get("th_open", -1))
    th_close = int(role_tbl.get("th_close", -1))
    tc_open = int(role_tbl.get("tc_open", -1))
    tc_close = int(role_tbl.get("tc_close", -1))
    tr_open = int(role_tbl.get("tr_open", -1))
    tr_close = int(role_tbl.get("tr_close", -1))
    role_map = role_tbl.get("role_first_tok", {})

    tok_w = [0.0] * T
    in_hdr = False
    hdr_seen = 0
    role = -1  # -1=mid-session continuation, 0=system, 1=user, 2=assistant, 3=tool
    in_think = False
    in_tc = False
    in_tr = False

    for i, tid in enumerate(ids_list):
        if tid == bos_id or tid == eos_id:
            in_hdr = False
            role = 0
            in_think = in_tc = in_tr = False
            tok_w[i] = 0.0
            continue
        if tid == sh_id:
            in_hdr = True
            hdr_seen = 0
            in_think = in_tc = in_tr = False
            tok_w[i] = 0.0
            continue
        if in_hdr:
            if tid == eh_id:
                in_hdr = False
            elif hdr_seen == 0:
                role = int(role_map.get(tid, -1))
                hdr_seen = 1
            tok_w[i] = 0.0
            continue
        if tid == eot_id:
            in_think = in_tc = in_tr = False
            tok_w[i] = 0.0
            continue
        if tid == th_open:
            in_think = True
            tok_w[i] = 0.0
            continue
        if tid == th_close:
            in_think = False
            tok_w[i] = 0.0
            continue
        if tid == tc_open:
            in_tc = True
            tok_w[i] = 0.0
            continue
        if tid == tc_close:
            in_tc = False
            tok_w[i] = 0.0
            continue
        if tid == tr_open:
            in_tr = True
            tok_w[i] = 0.0
            continue
        if tid == tr_close:
            in_tr = False
            tok_w[i] = 0.0
            continue

        if in_tc:
            tok_w[i] = w_tc
        elif in_think:
            tok_w[i] = w_think
        elif in_tr or role == 3:
            tok_w[i] = w_tool
        elif role == 2:
            tok_w[i] = w_reply
        elif role == 1:
            tok_w[i] = w_user
        elif role == 0:
            tok_w[i] = w_sys
        else:
            tok_w[i] = w_cont

    # Shift: position t predicts target token t+1
    out = [0.0] * T
    for t in range(T - 1):
        out[t] = tok_w[t + 1]
    return out


def _parallel_complex_scan(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor):
    """Exact differentiable parallel associative scan for s[t] = b[t] + a[t] * s[t-1].

    Shapes: ar, ai, br, bi are [C, H, D] float32.
    Takes only ceil(log2(C)) vectorized GPU ops (9 ops for C=512!) and handles arbitrary resets (a[t]=0).
    """
    C = br.shape[0]
    if C <= 1:
        return br, bi
    d = 1
    while d < C:
        ar_hi, ai_hi = ar[d:], ai[d:]
        ar_lo, ai_lo = ar[:-d], ai[:-d]
        br_lo, bi_lo = br[:-d], bi[:-d]

        nbr_hi = br[d:] + (ar_hi * br_lo - ai_hi * bi_lo)
        nbi_hi = bi[d:] + (ai_hi * br_lo + ar_hi * bi_lo)
        nar_hi = ar_hi * ar_lo - ai_hi * ai_lo
        nai_hi = ai_hi * ar_lo + ar_hi * ai_lo

        br = torch.cat((br[:d], nbr_hi), dim=0)
        bi = torch.cat((bi[:d], nbi_hi), dim=0)
        ar = torch.cat((ar[:d], nar_hi), dim=0)
        ai = torch.cat((ai[:d], nai_hi), dim=0)
        d <<= 1
    return br, bi


def apply_holo_chunk(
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
    """Exact chunked Spectral Negacyclic Holo-PPM* + AtomBridge with carried state.

    Matches `_apply_holo_ref` bit-accurately (float32 < 1e-5) across arbitrary chunk splits
    while using only ceil(log2(C)) parallel scan steps instead of an O(C) Python loop.
    Returns `(q_out, k_out, next_state)` with `next_state` detached.
    """
    C, H, _ = qf.shape
    if C == 0:
        return qf, kf, state
    q_sz = H // 4
    dk = dk_flat.reshape(C).bool()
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
    q_c0 = torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)
    k_c0 = torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM*
    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar0, ai0 = g * cr, g * ci  # [H_holo, 16]

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    xqr, xqi = xq[:, :, :16], xq[:, :, 16:]
    xkr, xki = xk[:, :, :16], xk[:, :, 16:]

    # Fold previous chunk's final state into index 0 when dk[0] is True
    if state is not None and bool(dk[0].item()):
        p_sqr, p_sqi, p_skr, p_ski, p_yk = state
        bqr0 = xqr[:1] + (ar0 * p_sqr - ai0 * p_sqi).unsqueeze(0)
        bqi0 = xqi[:1] + (ai0 * p_sqr + ar0 * p_sqi).unsqueeze(0)
        bkr0 = xkr[:1] + (ar0 * p_skr - ai0 * p_ski).unsqueeze(0)
        bki0 = xki[:1] + (ai0 * p_skr + ar0 * p_ski).unsqueeze(0)
        if C > 1:
            bqr = torch.cat((bqr0, xqr[1:]), dim=0)
            bqi = torch.cat((bqi0, xqi[1:]), dim=0)
            bkr = torch.cat((bkr0, xkr[1:]), dim=0)
            bki = torch.cat((bki0, xki[1:]), dim=0)
        else:
            bqr, bqi, bkr, bki = bqr0, bqi0, bkr0, bki0
    else:
        p_yk = state[4] if state is not None else None
        bqr, bqi, bkr, bki = xqr, xqi, xkr, xki

    dk_f = dk.float().view(C, 1, 1)
    # Index 0 already folded state; zero its recurrence multiplier for scan
    if C > 1:
        dk_scan = torch.cat((torch.zeros((1, 1, 1), dtype=torch.float32, device=qf.device), dk_f[1:]), dim=0)
    else:
        dk_scan = torch.zeros((1, 1, 1), dtype=torch.float32, device=qf.device)

    ar = ar0.unsqueeze(0) * dk_scan  # [C, H_holo, 16]
    ai = ai0.unsqueeze(0) * dk_scan

    sqr, sqi = _parallel_complex_scan(ar, ai, bqr, bqi)
    skr, ski = _parallel_complex_scan(ar, ai, bkr, bki)

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)  # [C, H_holo, 32]
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)  # [C, H_holo, 32]

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(C, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # Exact 1-hop KeyShift across chunk boundary
    if p_yk is None:
        yk_0 = torch.zeros((1, H_holo, 32), dtype=torch.float32, device=qf.device)
    else:
        yk_0 = p_yk.unsqueeze(0)
    yk_prev = torch.cat([yk_0, yk[:-1]], dim=0) if C > 1 else yk_0
    if state is None:
        v1 = dk.clone()
        v1[0] = False
    else:
        v1 = dk
    k_hi_out = torch.where(v1.view(C, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_c1 = torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1)
    k_c1 = torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1)

    next_state = (
        sqr[-1].detach(),
        sqi[-1].detach(),
        skr[-1].detach(),
        ski[-1].detach(),
        yk[-1].detach(),
    )
    return torch.cat([q_c0, q_c1], dim=1), torch.cat([k_c0, k_c1], dim=1), next_state


def _sdpa_chunk_attn(q: torch.Tensor, k_ctx: torch.Tensor, v_ctx: torch.Tensor, window: int) -> torch.Tensor:
    """Exact reference bottom-right causal + sliding-window attention for q[Lq,H,D], k_ctx[Lk,KV,D]."""
    Lq, H, D = q.shape
    Lk = k_ctx.shape[0]
    enable_gqa = H != k_ctx.shape[1]
    qi = q.transpose(0, 1).unsqueeze(0).float()
    ki = k_ctx.transpose(0, 1).unsqueeze(0).float()
    vi = v_ctx.transpose(0, 1).unsqueeze(0).float()
    offset = Lk - Lq
    q_pos = torch.arange(Lq, device=q.device)[:, None] + offset
    k_pos = torch.arange(Lk, device=q.device)[None, :]
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & ((q_pos - k_pos) <= window)
    out = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
    return out.squeeze(0).transpose(0, 1).to(q.dtype)


class _FA2ChunkFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q: int, max_k: int, window: int):
        wl = int(window) if window > 0 else None
        wr = 0 if window > 0 else None
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng_state)
        ctx.max_q = max_q
        ctx.max_k = max_k
        ctx.wl = wl
        ctx.wr = wr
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


def _probe_chunk_attn_backend(H: int, KV: int, hd: int, dev: torch.device):
    """Runtime-verify non-square bottom-right causal+window FA3/FA2 vs exact SDPA on GPU."""
    key = (dev.index, H, KV, hd)
    if key in _CHUNK_ATTN_BACKEND:
        return _CHUNK_ATTN_BACKEND[key]
    if dev.type != "cuda":
        _CHUNK_ATTN_BACKEND[key] = ("sdpa", None, False)
        return _CHUNK_ATTN_BACKEND[key]

    import model as M

    Lq, Lk = 32, 96
    with torch.enable_grad():
        torch.manual_seed(0)
        q0 = torch.randn(Lq, H, hd, device=dev, dtype=torch.bfloat16)
        k0 = torch.randn(Lk, KV, hd, device=dev, dtype=torch.bfloat16)
        v0 = torch.randn(Lk, KV, hd, device=dev, dtype=torch.bfloat16)
        cu_q = torch.tensor([0, Lq], device=dev, dtype=torch.int32)
        cu_k = torch.tensor([0, Lk], device=dev, dtype=torch.int32)

        ref_glob = _sdpa_chunk_attn(q0, k0, v0, -1).float()
        ref_win = _sdpa_chunk_attn(q0, k0, v0, 40).float()

        fa3, glob_ok, win_ok = M.get_fa3_caps(H, KV, hd)
        if fa3 is not None and glob_ok:
            try:
                q_t = q0.detach().clone().requires_grad_(True)
                k_t = k0.detach().clone().requires_grad_(True)
                v_t = v0.detach().clone().requires_grad_(True)
                o_g = fa3.flash_attn_varlen_func(q_t, k_t, v_t, cu_q, cu_k, Lq, Lk, causal=True)
                o_g = o_g[0] if isinstance(o_g, tuple) else o_g
                torch.autograd.grad(o_g, (q_t, k_t, v_t), grad_outputs=torch.ones_like(o_g))
                ok_g = float((o_g.float() - ref_glob).abs().max().item()) < 2e-2
                ok_w = False
                if ok_g and win_ok:
                    o_w = fa3.flash_attn_varlen_func(
                        q_t, k_t, v_t, cu_q, cu_k, Lq, Lk, causal=True, window_size=(40, 0)
                    )
                    o_w = o_w[0] if isinstance(o_w, tuple) else o_w
                    torch.autograd.grad(o_w, (q_t, k_t, v_t), grad_outputs=torch.ones_like(o_w))
                    ok_w = float((o_w.float() - ref_win).abs().max().item()) < 2e-2
                if ok_g:
                    _CHUNK_ATTN_BACKEND[key] = ("fa3", fa3, ok_w)
                    return _CHUNK_ATTN_BACKEND[key]
            except Exception:
                pass

        try:
            q_t = q0.detach().clone().requires_grad_(True)
            k_t = k0.detach().clone().requires_grad_(True)
            v_t = v0.detach().clone().requires_grad_(True)
            o_g = _FA2ChunkFn.apply(q_t, k_t, v_t, cu_q, cu_k, Lq, Lk, -1)
            torch.autograd.grad(o_g, (q_t, k_t, v_t), grad_outputs=torch.ones_like(o_g))
            ok_g = float((o_g.float() - ref_glob).abs().max().item()) < 2e-2
            o_w = _FA2ChunkFn.apply(q_t, k_t, v_t, cu_q, cu_k, Lq, Lk, 40)
            torch.autograd.grad(o_w, (q_t, k_t, v_t), grad_outputs=torch.ones_like(o_w))
            ok_w = float((o_w.float() - ref_win).abs().max().item()) < 2e-2
            if ok_g and ok_w:
                _CHUNK_ATTN_BACKEND[key] = ("fa2", None, True)
                return _CHUNK_ATTN_BACKEND[key]
        except Exception:
            pass

    _CHUNK_ATTN_BACKEND[key] = ("sdpa", None, True)
    return _CHUNK_ATTN_BACKEND[key]


def gau_chunk_attn(q: torch.Tensor, k_ctx: torch.Tensor, v_ctx: torch.Tensor, window: int) -> torch.Tensor:
    """Fast verified bottom-right causal + sliding-window attention for chunked TTT."""
    Lq, H, hd = q.shape
    Lk = k_ctx.shape[0]
    if not q.is_cuda or q.dtype != torch.bfloat16:
        return _sdpa_chunk_attn(q, k_ctx, v_ctx, window)
    kind, fa3, win_ok = _probe_chunk_attn_backend(H, k_ctx.shape[1], hd, q.device)
    cu_q = torch.tensor([0, Lq], device=q.device, dtype=torch.int32)
    cu_k = torch.tensor([0, Lk], device=q.device, dtype=torch.int32)
    if kind == "fa3":
        if window < 0:
            o = fa3.flash_attn_varlen_func(q, k_ctx, v_ctx, cu_q, cu_k, Lq, Lk, causal=True)
            return o[0] if isinstance(o, tuple) else o
        if win_ok:
            o = fa3.flash_attn_varlen_func(
                q, k_ctx, v_ctx, cu_q, cu_k, Lq, Lk, causal=True, window_size=(window, 0)
            )
            return o[0] if isinstance(o, tuple) else o
        return _FA2ChunkFn.apply(q, k_ctx, v_ctx, cu_q, cu_k, Lq, Lk, window)
    if kind == "fa2":
        return _FA2ChunkFn.apply(q, k_ctx, v_ctx, cu_q, cu_k, Lq, Lk, window)
    return _sdpa_chunk_attn(q, k_ctx, v_ctx, window)


def _layer_pre_chunk(
    blk,
    x: torch.Tensor,
    x0: torch.Tensor,
    skip,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: torch.Tensor,
    sk_c: torch.Tensor,
    holo_state,
):
    """Chunked pre-attention GAU projection with exact Holo-PPM* state carry."""
    import model as M

    C = x.shape[0]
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

    sig = torch.sigmoid(F.linear(h[:, : blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()
    else:
        v = (v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()

    qf = F.rms_norm(q_raw.view(C, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.view(1, blk.H, blk.hd)
    kf = F.rms_norm(k_raw.view(C, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.view(1, blk.KV, blk.hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
    if blk.ss_gain is not None and lp_c is not None:
        ss_scale = 1.0 + lp_c.view(C, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = M.apply_partial_rope_f32(qf, cos, sin, blk.r_dim)
    kf = M.apply_partial_rope_f32(kf, cos, sin, blk.r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (lp_c is not None) and (blk.r_dim == 32) and (C > 0)
    if has_rec:
        lp_1d = lp_c.reshape(C).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
        kf[:, :, 15] = t_lin.view(C, 1)
        kf[:, :, 31] = t_log.view(C, 1)

    next_state = holo_state
    if has_holo:
        qf, kf, next_state = apply_holo_chunk(
            qf, kf, ve.view(C, blk.KV, blk.hd).float(), dk_c,
            lp_c, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k,
            blk.atom_q, blk.atom_k, state=holo_state,
        )
    elif blk.do_shift and blk.r_dim < blk.hd and C > 0:
        k_hi = kf[:, :, blk.r_dim :]
        prev0 = holo_state if holo_state is not None else torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([prev0, k_hi[:-1]], dim=0) if C > 1 else prev0
        v_mask = dk_c.clone()
        if holo_state is None:
            v_mask[0] = False
        k_sh = torch.where(v_mask.view(C, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, : blk.r_dim], k_sh], dim=-1)
        next_state = k_hi[-1:].detach()

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sk_c is not None and C > 0:
        sm = sk_c.view(C, 1, 1)
        ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(C, blk.KV, blk.hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(C, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(C, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out, next_state


def _layer_post_and_mlp(blk, x, u, av, v, w_o, w_gate, w_up, w_down):
    """Post-attention GAU readout + SwiGLU FFN using working (possibly adapted) weights."""
    import model as M

    x_mid = M.gau_post(
        x, u, av, v, blk.diag_beta, w_o,
        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )
    if blk.mlp_dim > 0:
        h_mlp = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=blk.mlp_layernorm, eps=blk.eps).to(x_mid.dtype)
        dt = h_mlp.dtype
        g = F.linear(h_mlp, w_gate.to(dt))
        up = F.linear(h_mlp, w_up.to(dt))
        act = (F.silu(g.float()) * up.float()).to(dt)
        o_mlp = F.linear(act, w_down.to(dt))
        return x_mid + F.rms_norm(o_mlp.float(), (o_mlp.shape[-1],), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
    return x_mid


def _safe_trunk_step(p0, delta, s_ema, g, p0_rms, p0_norm, eta, lam, max_step_rel, max_total_rel):
    """Global-RMS elastic trust-region update for one trunk matrix (cannot blow up)."""
    gf = g.float()
    g_rms_sq = float(gf.square().mean().item())
    if not math.isfinite(g_rms_sq) or g_rms_sq <= 1e-20:
        delta.mul_(1.0 - lam)
        return s_ema
    if s_ema <= 0.0:
        s_ema = g_rms_sq
    else:
        s_ema = 0.8 * s_ema + 0.2 * g_rms_sq
    inv_rms = 1.0 / math.sqrt(s_ema + 1e-12)
    step = gf * (-eta * inv_rms * p0_rms)
    s_norm = float(torch.linalg.vector_norm(step).item())
    max_s = max_step_rel * p0_norm
    if s_norm > max_s and s_norm > 0.0:
        step.mul_(max_s / s_norm)
    delta.mul_(1.0 - lam).add_(step)
    d_norm = float(torch.linalg.vector_norm(delta).item())
    max_d = max_total_rel * p0_norm
    if d_norm > max_d and d_norm > 0.0:
        delta.mul_(max_d / d_norm)
    return s_ema


class _HeadTTTState:
    """2TS/3TS Per-Row Spherical Online Krause-RMS + Bijective-Conjugate `lm_head` TTT state.

    - When `per_row_rms=True` (default for spherical head): uses exact per-vocab-row online
      Krause-RMS (`acc_g2` of shape `[V]` + empirical-Bayes `phi_prior` directly, NO 13x
      sparsity dilution, NO double inversion, ZERO GPU-CPU `.item()` sync), 2TS/3TS damped
      accumulation (`ultra`, `fast`, `slow`) in the hypersphere tangent space of `w0_unit`,
      and exact row-norm spherical retraction (`||w_cur[v]||_2 == ||w0[v]||_2`).
    - Mirrors gradients across strictly 1-to-1 bijective RFC-8259 escape pairs (`bij_lut`: raw <->
      single-escaped, excluding many-to-one gutters) so `<tool_response>` observations pre-adapt
      escaped `<tool_call>` rows.
    """

    def __init__(
        self,
        w0: torch.Tensor,
        inv_f,
        eta_fast: float,
        lam_fast: float,
        eta_slow: float,
        lam_slow: float,
        max_row_step: float,
        max_row_tot: float,
        spherical: bool = True,
        bij_src=None,
        bij_dst=None,
        conj_alpha: float = 0.0,
        per_row_rms: bool = False,
        eta_ultra: float = 0.0,
        lam_ultra: float = 0.28,
        phi_prior=None,
    ):
        self.w0 = w0
        V, D = w0.shape
        self.D = int(D)
        self.inv_D = 1.0 / float(max(1, D))
        self.sat_scale = 0.5 * float(D)
        self.w0_rms = float(w0.square().mean().sqrt().clamp(min=1e-6).item())
        self.row_norms = torch.linalg.vector_norm(w0, dim=-1, keepdim=True).clamp(min=1e-10)
        self.w0_unit = w0 / self.row_norms
        self.inv_f = inv_f
        self.phi_prior = phi_prior if phi_prior is not None else torch.ones(V, dtype=torch.float32, device=w0.device)
        self.per_row_rms = bool(per_row_rms)
        self.eta_ultra = float(eta_ultra)
        self.lam_ultra = float(lam_ultra)
        self.eta_fast = float(eta_fast)
        self.lam_fast = float(lam_fast)
        self.eta_slow = float(eta_slow)
        self.lam_slow = float(lam_slow)
        self.max_row_step = float(max_row_step)
        self.max_row_tot = float(max_row_tot)
        self.spherical = bool(spherical)
        self.bij_src = bij_src
        self.bij_dst = bij_dst
        self.conj_alpha = float(conj_alpha) if (bij_src is not None and bij_dst is not None) else 0.0
        self.d_ultra = torch.zeros_like(w0) if self.eta_ultra > 0.0 else None
        self.d_fast = torch.zeros_like(w0) if self.eta_fast > 0.0 else None
        self.d_slow = torch.zeros_like(w0) if self.eta_slow > 0.0 else None
        self.acc_g2 = torch.zeros(V, dtype=torch.float32, device=w0.device) if self.per_row_rms else None
        self.w_cur = w0.clone()
        self.s_ema = 0.0
        self.active = (self.eta_ultra > 0.0) or (self.eta_fast > 0.0) or (self.eta_slow > 0.0)

    def reset(self):
        if self.d_ultra is not None:
            self.d_ultra.zero_()
        if self.d_fast is not None:
            self.d_fast.zero_()
        if self.d_slow is not None:
            self.d_slow.zero_()
        if self.acc_g2 is not None:
            self.acc_g2.zero_()
        self.w_cur.copy_(self.w0)
        self.s_ema = 0.0

    def current_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.per_row_rms:
            return self.w_cur.to(dtype)
        w = self.w0
        if self.d_fast is not None:
            w = w + self.d_fast
        if self.d_slow is not None:
            w = w + self.d_slow
        if self.spherical:
            wn = torch.linalg.vector_norm(w, dim=-1, keepdim=True).clamp(min=1e-6)
            w = w * (self.row_norms / wn)
        return w.to(dtype)

    def step(self, g_head: torch.Tensor, h_rms=None):
        if not self.active:
            return
        gf = g_head.float()
        if self.conj_alpha > 0.0 and self.bij_src is not None and self.bij_src.numel() > 0:
            g_mirror = gf.index_select(0, self.bij_src)
            gf = gf.clone()
            gf.index_add_(0, self.bij_dst, g_mirror, alpha=self.conj_alpha)

        if self.per_row_rms:
            # Zero-sync Per-Row Spherical Online Krause-RMS (eliminates 13x sparsity dilution)
            if h_rms is not None:
                gf = gf / h_rms
            self.acc_g2.add_(gf.square().sum(dim=-1), alpha=self.inv_D)
            row_pre = self.phi_prior * torch.rsqrt(1.0 + self.sat_scale * self.acc_g2)
            u = (gf * row_pre[:, None]) * self.row_norms
            u_perp = u - (u * self.w0_unit).sum(dim=-1, keepdim=True) * self.w0_unit
            u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
            u_perp.mul_(torch.clamp((self.max_row_step * self.row_norms) / u_norm.clamp(min=1e-12), max=1.0))

            delta_tot = None
            if self.d_ultra is not None:
                self.d_ultra.mul_(1.0 - self.lam_ultra).add_(u_perp, alpha=-self.eta_ultra)
                delta_tot = self.d_ultra.clone()
            if self.d_fast is not None:
                self.d_fast.mul_(1.0 - self.lam_fast).add_(u_perp, alpha=-self.eta_fast)
                delta_tot = self.d_fast.clone() if delta_tot is None else delta_tot.add_(self.d_fast)
            if self.d_slow is not None:
                self.d_slow.mul_(1.0 - self.lam_slow).add_(u_perp, alpha=-self.eta_slow)
                delta_tot = self.d_slow.clone() if delta_tot is None else delta_tot.add_(self.d_slow)

            if delta_tot is not None:
                delta_tot.sub_((delta_tot * self.w0_unit).sum(dim=-1, keepdim=True) * self.w0_unit)
                d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
                delta_tot.mul_(torch.clamp((self.max_row_tot * self.row_norms) / d_norm.clamp(min=1e-12), max=1.0))
                w_new = self.w0 + delta_tot
                self.w_cur = w_new * (self.row_norms / torch.linalg.vector_norm(w_new, dim=-1, keepdim=True).clamp(min=1e-10))
            return

        if self.inv_f is not None:
            gf = gf * self.inv_f
        if self.spherical:
            w_cur = self.w0 + (self.d_fast if self.d_fast is not None else 0.0)
            if self.d_slow is not None:
                w_cur = w_cur + self.d_slow
            u_cur = w_cur / torch.linalg.vector_norm(w_cur, dim=-1, keepdim=True).clamp(min=1e-6)
            radial = (gf * u_cur).sum(dim=-1, keepdim=True)
            gf = gf - radial * u_cur

        g_rms_sq = float(gf.square().mean().item())
        if not math.isfinite(g_rms_sq) or g_rms_sq <= 1e-20:
            if self.d_fast is not None:
                self.d_fast.mul_(1.0 - self.lam_fast)
            if self.d_slow is not None:
                self.d_slow.mul_(1.0 - self.lam_slow)
            return
        if self.s_ema <= 0.0:
            self.s_ema = g_rms_sq
        else:
            self.s_ema = 0.8 * self.s_ema + 0.2 * g_rms_sq
        inv_rms = 1.0 / math.sqrt(self.s_ema + 1e-12)
        g_unit = gf * (inv_rms * self.w0_rms)

        if self.d_fast is not None and self.eta_fast > 0.0:
            st_f = g_unit * (-self.eta_fast)
            srn_f = torch.linalg.vector_norm(st_f, dim=-1, keepdim=True).clamp(min=1e-12)
            st_f.mul_(torch.clamp((self.max_row_step * self.row_norms) / srn_f, max=1.0))
            self.d_fast.mul_(1.0 - self.lam_fast).add_(st_f)
            drn_f = torch.linalg.vector_norm(self.d_fast, dim=-1, keepdim=True).clamp(min=1e-12)
            self.d_fast.mul_(torch.clamp((self.max_row_tot * self.row_norms) / drn_f, max=1.0))

        if self.d_slow is not None and self.eta_slow > 0.0:
            st_s = g_unit * (-self.eta_slow)
            srn_s = torch.linalg.vector_norm(st_s, dim=-1, keepdim=True).clamp(min=1e-12)
            st_s.mul_(torch.clamp((self.max_row_step * self.row_norms) / srn_s, max=1.0))
            self.d_slow.mul_(1.0 - self.lam_slow).add_(st_s)
            drn_s = torch.linalg.vector_norm(self.d_slow, dim=-1, keepdim=True).clamp(min=1e-12)
            self.d_slow.mul_(torch.clamp((self.max_row_tot * self.row_norms) / drn_s, max=1.0))


def run_turn_causal_ttt(
    model,
    ids_1d: torch.Tensor,
    ids_cpu: torch.Tensor,
    rope,
    eos_id: int,
    eot_id: int,
    role_tbl: dict,
    delim_ids: set,
    ttt_cfg: dict,
    head_fisher=None,
    precomputed=None,
    bij_lut=None,
):
    """Execute strictly causal, zero-state-leakage Delimiter-Aligned Split-Trunk TTT on one window.

    Returns `(logits [T, V] float32, h_adapted [T, D] float32)` so downstream `SessionPointerV2`
    can operate directly on the TTT-adapted representations and logits!
    """
    import model as M

    T = int(ids_1d.shape[0])
    dev = ids_1d.device
    V, D = model.lm_head.weight.shape
    dt = torch.bfloat16 if (dev.type == "cuda") else torch.float32
    ids_list = ids_cpu.tolist() if isinstance(ids_cpu, torch.Tensor) else list(ids_cpu)

    cu, max_seqlen, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=eos_id)
    cos = rope[0].index_select(0, pos_ids)
    sin = rope[1].index_select(0, pos_ids)
    log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_local = (~doc_keep) | (ids_1d == eot_id) if eot_id >= 0 else (~doc_keep)
    doc_keep_list = doc_keep.tolist()

    scope = str(ttt_cfg.get("scope", "last_mlp_head"))
    k_top = int(ttt_cfg.get("n_top", ttt_cfg.get("k_top", 4)))
    eta_trunk = float(ttt_cfg.get("eta_trunk", 0.0))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    eta_head_ultra = float(ttt_cfg.get("eta_head_ultra", 0.0))
    eta_head_fast = float(ttt_cfg.get("eta_head_fast", eta_head))
    eta_head_slow = float(ttt_cfg.get("eta_head_slow", 0.0))
    decay_def = float(ttt_cfg.get("decay", 0.02))
    lam_trunk = float(ttt_cfg.get("lam_trunk", decay_def))
    lam_head_ultra = float(ttt_cfg.get("lam_head_ultra", 0.28))
    lam_head_fast = float(ttt_cfg.get("lam_head_fast", ttt_cfg.get("lam_head", decay_def)))
    lam_head_slow = float(ttt_cfg.get("lam_head_slow", 0.005))
    spherical_head = bool(ttt_cfg.get("spherical_head", False))
    per_row_rms = bool(ttt_cfg.get("per_row_rms", False))
    conj_alpha = float(ttt_cfg.get("conj_alpha", 0.0))
    c_min = int(ttt_cfg.get("c_min", 64))
    c_max = int(ttt_cfg.get("c_max", 512))
    max_step_rel = float(ttt_cfg.get("max_step_rel", 0.004))
    max_total_rel = float(ttt_cfg.get("max_rel_trunk", ttt_cfg.get("max_total_rel", 0.05)))
    max_row_step = float(ttt_cfg.get("max_row_step", 0.35 if per_row_rms else 0.015))
    max_row_tot = float(ttt_cfg.get("max_rel_head", ttt_cfg.get("max_row_tot", 0.28 if per_row_rms else 0.08)))
    head_active = (eta_head_ultra > 0.0) or (eta_head_fast > 0.0) or (eta_head_slow > 0.0)

    chunks = compute_causal_chunks(ids_list, delim_ids, c_min=c_min, c_max=c_max, eos_id=eos_id)
    w_list = compute_ttt_role_weights(ids_list, role_tbl, w_cfg=ttt_cfg.get("w_cfg"))
    w_csum = [0.0] * (T + 1)
    acc_w = 0.0
    for idx_w in range(T):
        acc_w += w_list[idx_w]
        w_csum[idx_w + 1] = acc_w
    w_all = torch.tensor(w_list, dtype=torch.float32, device=dev)

    # Empirical-Bayes inverse-RMS Fisher prior (`head_fisher` is ALREADY rsqrt(1 + alpha * nu / med)!)
    phi_prior = None
    inv_f = None
    if head_fisher is not None and head_active:
        hf = head_fisher.to(device=dev, dtype=torch.float32).clamp(min=1e-6)
        if per_row_rms:
            phi_prior = hf
        else:
            hf_mean = hf.mean().clamp(min=1e-12)
            inv_f = (hf / hf_mean).clamp(0.25, 1.5).unsqueeze(-1)

    bij_src = bij_dst = None
    if conj_alpha > 0.0 and bij_lut is not None and head_active:
        bl = torch.as_tensor(bij_lut, dtype=torch.long, device=dev)
        if bl.numel() == V:
            valid_b = (bl >= 0) & (bl < V)
            bij_src = valid_b.nonzero(as_tuple=False).reshape(-1)
            bij_dst = bl.index_select(0, bij_src)

    # Base lm_head copy (never mutates model.lm_head.weight)
    w_head0 = model.lm_head.weight.detach().float()
    head_st = _HeadTTTState(
        w_head0,
        inv_f=inv_f,
        eta_fast=eta_head_fast,
        lam_fast=lam_head_fast,
        eta_slow=eta_head_slow,
        lam_slow=lam_head_slow,
        max_row_step=max_row_step,
        max_row_tot=max_row_tot,
        spherical=spherical_head,
        bij_src=bij_src,
        bij_dst=bij_dst,
        conj_alpha=conj_alpha,
        per_row_rms=per_row_rms,
        eta_ultra=eta_head_ultra,
        lam_ultra=lam_head_ultra,
        phi_prior=phi_prior,
    )

    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)
    out_h = torch.empty((T, D), dtype=torch.float32, device=dev)

    # ------------------------------------------------------------ Scope 1: head_only (ZERO autograd, pure IEEE FP32!)
    if scope == "head_only":
        if precomputed is not None and "h_static" in precomputed:
            h_static = precomputed["h_static"]
        else:
            with torch.no_grad():
                h_static = model.hidden(
                    ids_1d, cos, sin, doc_keep, cu, max_seqlen,
                    log_pos=log_pos, sink_local=sink_local,
                ).detach()
        out_h.copy_(h_static.float())
        neg_ones = torch.full((max(1, c_max), 1), -1.0, dtype=torch.float32, device=dev)
        with torch.no_grad(), _ieee_fp32_ctx(dev.type == "cuda"):
            for a, b in chunks:
                if a > 0 and not doc_keep_list[a]:
                    head_st.reset()
                hc_f = h_static[a:b].float()
                w_cur = head_st.current_weight(torch.float32)
                lc = F.linear(hc_f, w_cur)
                out_logits[a:b] = lc
                m = b - a - 1
                if head_active and m >= 1 and (w_csum[b - 1] - w_csum[a]) >= 4.0:
                    wc = w_all[a : b - 1]
                    tgt_c = ids_1d[a + 1 : b]
                    dl = torch.softmax(lc[:-1], dim=-1)
                    if m <= neg_ones.shape[0]:
                        dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                    else:
                        dl.scatter_add_(1, tgt_c[:, None], torch.full((m, 1), -1.0, dtype=torch.float32, device=dev))
                    denom = float(m) if per_row_rms else wc.sum().clamp(min=1e-6)
                    dl.mul_((wc / denom)[:, None])
                    g_h = torch.mm(dl.t(), hc_f[:-1])
                    h_rms = hc_f[:-1].square().mean().sqrt().clamp(min=1e-6) if per_row_rms else None
                    head_st.step(g_h, h_rms=h_rms)
        return out_logits, out_h

    # ------------------------------------------------------------ Scope 2: last_mlp_head (pure IEEE FP32, ZERO BF16 ULP cliff!)
    L = len(model.layers)
    last_blk = model.layers[L - 1]
    if scope == "last_mlp_head" and last_blk.mlp_dim > 0:
        if precomputed is not None and "x_mid_last" in precomputed:
            x_mid_last = precomputed["x_mid_last"]
        else:
            with torch.no_grad():
                x_mid_last = model.hidden_before_last_mlp(
                    ids_1d, cos, sin, doc_keep, cu, max_seqlen,
                    log_pos=log_pos, sink_local=sink_local,
                ).detach()

        trunk_base = [
            last_blk.w_gate.weight.detach().float(),
            last_blk.w_up.weight.detach().float(),
            last_blk.w_down.weight.detach().float(),
        ]
        trunk_rms = [float(p.square().mean().sqrt().clamp(min=1e-6).item()) for p in trunk_base]
        trunk_norm = [float(torch.linalg.vector_norm(p).clamp(min=1e-6).item()) for p in trunk_base]
        trunk_delta = [torch.zeros_like(p) for p in trunk_base]
        trunk_sema = [0.0 for _ in trunk_base]
        ln_mlp = last_blk.mlp_layernorm.detach().float()
        ln_post = last_blk.post_mlp_layernorm.detach().float()
        ln_fin = model.norm.detach().float()
        eps = float(last_blk.eps)
        ptr_static_h = bool(ttt_cfg.get("ptr_static_h", True))
        with _ieee_fp32_ctx(dev.type == "cuda"):
            if ptr_static_h:
                with torch.no_grad():
                    wgs, wus, wds = trunk_base[0], trunk_base[1], trunk_base[2]
                    for s0 in range(0, T, 4096):
                        s1 = min(T, s0 + 4096)
                        xms = x_mid_last[s0:s1].float()
                        hms = F.rms_norm(xms, (D,), weight=ln_mlp, eps=eps)
                        acts = F.silu(F.linear(hms, wgs)) * F.linear(hms, wus)
                        oms = F.linear(acts, wds)
                        xos = xms + F.rms_norm(oms, (D,), weight=ln_post, eps=eps)
                        out_h[s0:s1] = F.rms_norm(xos, (D,), weight=ln_fin, eps=eps)

            for a, b in chunks:
                if a > 0 and not doc_keep_list[a]:
                    head_st.reset()
                    for idx_p in range(3):
                        trunk_delta[idx_p].zero_()
                        trunk_sema[idx_p] = 0.0
                xm_c = x_mid_last[a:b].float()
                m = b - a - 1
                do_upd = (eta_trunk > 0.0 or head_active) and m >= 1 and (w_csum[b - 1] - w_csum[a]) >= 4.0
                if do_upd:
                    with torch.enable_grad():
                        wg = (trunk_base[0] + trunk_delta[0]).detach().requires_grad_(eta_trunk > 0.0)
                        wu = (trunk_base[1] + trunk_delta[1]).detach().requires_grad_(eta_trunk > 0.0)
                        wd = (trunk_base[2] + trunk_delta[2]).detach().requires_grad_(eta_trunk > 0.0)
                        wh = head_st.current_weight(torch.float32).detach().requires_grad_(head_active)

                        h_mlp = F.rms_norm(xm_c, (D,), weight=ln_mlp, eps=eps)
                        act = F.silu(F.linear(h_mlp, wg)) * F.linear(h_mlp, wu)
                        o_mlp = F.linear(act, wd)
                        x_out = xm_c + F.rms_norm(o_mlp, (D,), weight=ln_post, eps=eps)
                        h_c = F.rms_norm(x_out, (D,), weight=ln_fin, eps=eps)
                        lc = F.linear(h_c, wh)

                        if not ptr_static_h:
                            out_h[a:b] = h_c.detach()
                        out_logits[a:b] = lc.detach()

                        wc = w_all[a : b - 1]
                        tgt_c = ids_1d[a + 1 : b]
                        denom = float(m) if per_row_rms else wc.sum().clamp(min=1e-6)
                        loss = (F.cross_entropy(lc[:-1], tgt_c, reduction="none") * wc).sum() / denom
                        req_vars = []
                        if eta_trunk > 0.0:
                            req_vars.extend([wg, wu, wd])
                        if head_active:
                            req_vars.append(wh)
                        grads = torch.autograd.grad(loss, req_vars)

                    gi = 0
                    if eta_trunk > 0.0:
                        for idx_p in range(3):
                            trunk_sema[idx_p] = _safe_trunk_step(
                                trunk_base[idx_p], trunk_delta[idx_p], trunk_sema[idx_p], grads[gi],
                                trunk_rms[idx_p], trunk_norm[idx_p], eta_trunk, lam_trunk, max_step_rel, max_total_rel,
                            )
                            gi += 1
                    if head_active:
                        h_rms = h_c[:-1].detach().square().mean().sqrt().clamp(min=1e-6) if per_row_rms else None
                        head_st.step(grads[gi], h_rms=h_rms)
                else:
                    with torch.no_grad():
                        wg = trunk_base[0] + trunk_delta[0]
                        wu = trunk_base[1] + trunk_delta[1]
                        wd = trunk_base[2] + trunk_delta[2]
                        wh = head_st.current_weight(torch.float32)
                        h_mlp = F.rms_norm(xm_c, (D,), weight=ln_mlp, eps=eps)
                        act = F.silu(F.linear(h_mlp, wg)) * F.linear(h_mlp, wu)
                        o_mlp = F.linear(act, wd)
                        x_out = xm_c + F.rms_norm(o_mlp, (D,), weight=ln_post, eps=eps)
                        h_c = F.rms_norm(x_out, (D,), weight=ln_fin, eps=eps)
                        if not ptr_static_h:
                            out_h[a:b] = h_c
                        out_logits[a:b] = F.linear(h_c, wh)
        return out_logits, out_h

    # ------------------------------------------------------------ Scope 3: top_mlp_o_head (Top-K full KV-cached)
    k_top = max(1, min(k_top, L - (L // 2)))
    split_layer = L - k_top
    if precomputed is not None and "x_split" in precomputed:
        x_split = precomputed["x_split"]
        x0_all = precomputed["x0"]
        skips_all = precomputed["enc_skips"]
        dk_flat = precomputed["dk_flat"]
        lp_flat = precomputed["lp_flat"]
        sink_global = precomputed["sink_global"]
        sink_loc = precomputed["sink_loc"]
    else:
        with torch.no_grad():
            x_split, x0_all, skips_all, dk_flat, lp_flat, sink_global, sink_loc = model.hidden_prefix(
                ids_1d, cos, sin, doc_keep, cu, max_seqlen, split_layer,
                log_pos=log_pos, sink_local=sink_local,
            )
            x_split = x_split.detach()
            x0_all = x0_all.detach()
            skips_all = [s.detach() for s in skips_all]

    # Allocate exact causal KV caches and Holo-PPM* states for top k_top layers
    k_caches = [
        torch.empty((T, model.layers[split_layer + j].KV, model.layers[split_layer + j].hd), dtype=dt, device=dev)
        for j in range(k_top)
    ]
    v_caches = [
        torch.empty((T, model.layers[split_layer + j].KV, model.layers[split_layer + j].hd), dtype=dt, device=dev)
        for j in range(k_top)
    ]
    holo_states = [None for _ in range(k_top)]

    # Working weight states for adapted params per top layer: (w_o, w_gate, w_up, w_down)
    layer_bases = []
    layer_deltas = []
    layer_rms = []
    layer_norms = []
    layer_semas = []
    for j in range(k_top):
        blk = model.layers[split_layer + j]
        ps = [blk.w_o.weight.detach().float()]
        if blk.mlp_dim > 0:
            ps.extend([
                blk.w_gate.weight.detach().float(),
                blk.w_up.weight.detach().float(),
                blk.w_down.weight.detach().float(),
            ])
        layer_bases.append(ps)
        layer_deltas.append([torch.zeros_like(p) for p in ps])
        layer_rms.append([float(p.square().mean().sqrt().clamp(min=1e-6).item()) for p in ps])
        layer_norms.append([float(torch.linalg.vector_norm(p).clamp(min=1e-6).item()) for p in ps])
        layer_semas.append([0.0 for _ in ps])

    ln_fin = model.norm.detach()
    eps_fin = float(model.c["eps"])

    # Track last document start for multi-doc safety (always 0 for single-session dev windows)
    doc_starts_np = (~dk_flat).nonzero(as_tuple=False).reshape(-1).tolist()

    for a, b in chunks:
        if a > 0 and not doc_keep_list[a]:
            head_st.reset()
            for j in range(k_top):
                for p_idx in range(len(layer_deltas[j])):
                    layer_deltas[j][p_idx].zero_()
                    layer_semas[j][p_idx] = 0.0
        m = b - a - 1
        do_upd = (eta_trunk > 0.0 or head_active) and m >= 1 and (w_csum[b - 1] - w_csum[a]) >= 4.0
        # Find active document start <= a
        doc_lo = 0
        for ds in doc_starts_np:
            if ds <= a:
                doc_lo = ds
            else:
                break

        ctx_mgr = torch.enable_grad() if do_upd else torch.no_grad()
        with ctx_mgr:
            x_c = x_split[a:b]
            x0_c = x0_all[a:b]
            cos_c = cos[a:b]
            sin_c = sin[a:b]
            dk_c = dk_flat[a:b]
            lp_c = lp_flat[a:b]
            sg_c = sink_global[a:b]
            sl_c = sink_loc[a:b]

            req_vars = []
            req_meta = []  # (j, p_idx)
            for j in range(k_top):
                l_idx = split_layer + j
                blk = model.layers[l_idx]
                sk_c = sg_c if blk.window < 0 else sl_c
                skip_c = skips_all[L - 1 - l_idx][a:b] if blk.use_skip else None

                # For layer j==0, pre-attention doesn't depend on adapted weights -> run under no_grad!
                if j == 0 and do_upd:
                    with torch.no_grad():
                        u_c, v_c, q_c, k_c, nxt_st = _layer_pre_chunk(
                            blk, x_c, x0_c, skip_c, cos_c, sin_c, dk_c, lp_c, sk_c, holo_states[j]
                        )
                        k_caches[j][a:b].copy_(k_c)
                        v_caches[j][a:b].copy_(v_c)
                        k_lo = max(doc_lo, a - blk.window) if blk.window > 0 else doc_lo
                        av_c = gau_chunk_attn(q_c, k_caches[j][k_lo:b], v_caches[j][k_lo:b], blk.window)
                    u_c, v_c, av_c = u_c.detach(), v_c.detach(), av_c.detach()
                else:
                    u_c, v_c, q_c, k_c, nxt_st = _layer_pre_chunk(
                        blk, x_c, x0_c, skip_c, cos_c, sin_c, dk_c, lp_c, sk_c, holo_states[j]
                    )
                    k_lo = max(doc_lo, a - blk.window) if blk.window > 0 else doc_lo
                    if a > k_lo:
                        k_ctx = torch.cat((k_caches[j][k_lo:a], k_c), dim=0)
                        v_ctx = torch.cat((v_caches[j][k_lo:a], v_c), dim=0)
                    else:
                        k_ctx, v_ctx = k_c, v_c
                    av_c = gau_chunk_attn(q_c, k_ctx, v_ctx, blk.window)
                    k_caches[j][a:b].copy_(k_c.detach())
                    v_caches[j][a:b].copy_(v_c.detach())

                holo_states[j] = nxt_st

                # Build working adapted weights for (w_o, w_gate, w_up, w_down)
                w_vars = []
                for p_idx, (p0, dlt) in enumerate(zip(layer_bases[j], layer_deltas[j])):
                    w_t = (p0 + dlt).to(dt).detach()
                    if do_upd and eta_trunk > 0.0:
                        w_t.requires_grad_(True)
                        req_vars.append(w_t)
                        req_meta.append((j, p_idx))
                    w_vars.append(w_t)

                w_o_v = w_vars[0]
                if blk.mlp_dim > 0:
                    x_c = _layer_post_and_mlp(blk, x_c, u_c, av_c, v_c, w_o_v, w_vars[1], w_vars[2], w_vars[3])
                else:
                    x_c = _layer_post_and_mlp(blk, x_c, u_c, av_c, v_c, w_o_v, None, None, None)

            h_c = F.rms_norm(x_c.float(), (D,), weight=ln_fin, eps=eps_fin).to(dt)
            wh = head_st.current_weight(dt).detach()
            if do_upd and head_active:
                wh.requires_grad_(True)
                req_vars.append(wh)
                req_meta.append((-1, -1))
            lc = F.linear(h_c, wh)

            out_h[a:b] = h_c.detach().float()
            out_logits[a:b] = lc.detach().float()

            if do_upd and req_vars:
                wc = w_all[a : b - 1]
                tgt_c = ids_1d[a + 1 : b]
                denom = float(m) if per_row_rms else wc.sum().clamp(min=1e-6)
                loss = (F.cross_entropy(lc[:-1].float(), tgt_c, reduction="none") * wc).sum() / denom
                grads = torch.autograd.grad(loss, req_vars)
                h_rms = h_c[:-1].detach().float().square().mean().sqrt().clamp(min=1e-6) if per_row_rms else None
                for (j, p_idx), g in zip(req_meta, grads):
                    if j == -1:
                        head_st.step(g, h_rms=h_rms)
                    else:
                        layer_semas[j][p_idx] = _safe_trunk_step(
                            layer_bases[j][p_idx], layer_deltas[j][p_idx], layer_semas[j][p_idx], g,
                            layer_rms[j][p_idx], layer_norms[j][p_idx], eta_trunk, lam_trunk,
                            max_step_rel, max_total_rel,
                        )

    return out_logits, out_h
