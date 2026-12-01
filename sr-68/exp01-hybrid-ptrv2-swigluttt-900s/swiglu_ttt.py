"""SwiGLUDynEval: Zero-Staleness Position-Wise Last-Layer SwiGLU + LM-Head Causal Dynamic Evaluation.

Because the final layer's SwiGLU FFN (w_gate, w_up, w_down) + final RMSNorm + lm_head is 100% position-wise:
  1. The entire L-layer GAU + (L-1)-layer SwiGLU trunk executes ONCE in fused Triton (~10ms per 32K window),
     returning `(x_mid_last, h_mlp_last)` with ZERO KV cache and ZERO KV staleness.
  2. Chunked (C=128..256) Krause Dynamic Evaluation adapts ~40M nonlinear synthesis + output parameters
     strictly causally: chunk [a, b) emits logits[a:b] using weights adapted ONLY from tokens <= a,
     then updates weights using targets ids[a+1 : b+1] (max index b), affecting only logits[b:].
  3. Scale-invariant per-tensor global chunk-RMS preconditioning + per-row head step clamp +
     Frobenius trust region + spring decay eliminates rare-row logit blowup (sr-44 #ef92280).
  4. Always stateless: operates on local FP32 clones per M.logits() call; saved model is never mutated.
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def swiglu_head_forward(
    x_mid_c: torch.Tensor,
    h_mlp_c: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    post_mlp_ln: torch.Tensor,
    final_norm: torch.Tensor,
    w_head: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dt = h_mlp_c.dtype
    g = F.linear(h_mlp_c, w_gate.to(dt))
    u = F.linear(h_mlp_c, w_up.to(dt))
    act = (F.silu(g.float()) * u.float()).to(dt)
    o = F.linear(act, w_down.to(dt))
    x_out = x_mid_c + _rms_norm(o, post_mlp_ln, eps)
    h_out = _rms_norm(x_out, final_norm, eps)
    logits = F.linear(h_out, w_head.to(dt)).float()
    return logits, h_out


def swiglu_static_hidden(model, x_mid: torch.Tensor, h_mlp: torch.Tensor) -> torch.Tensor:
    blk = model.layers[-1]
    dt = h_mlp.dtype
    g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
    u = F.linear(h_mlp, blk.w_up.weight.to(dt))
    act = (F.silu(g.float()) * u.float()).to(dt)
    o = F.linear(act, blk.w_down.weight.to(dt))
    x_out = x_mid + _rms_norm(o, blk.post_mlp_layernorm, blk.eps)
    return _rms_norm(x_out, model.norm, model.c["eps"])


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
    """Strictly causal left-to-right target weight scanner (0 lookahead).
    w[i] depends ONLY on ids_list[:i+1].
    Freezes <system> (0.0) and adapts strongly on <tool_call>, <tool_response>, <user>, and <think>.
    """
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
    """Pure-CPU chunk schedule; chunk [a, b) inspects ONLY indices <= b (strictly causal)."""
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


def swiglu_dyn_eval(
    model,
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    ids_1d: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    grms_map: Optional[Dict[str, float]],
    cfg: dict,
) -> torch.Tensor:
    """Strictly causal, stateless Last-Layer SwiGLU + LM-Head Dynamic Evaluation.
    Returns logits [T, V] float32. Never mutates `model`.
    """
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    dev = ids_1d.device
    blk = model.layers[-1]
    eps = float(blk.eps)

    chunk = max(16, int(cfg.get("chunk", 256)))
    eta_mlp = float(cfg.get("eta_mlp", 0.0))
    eta_head = float(cfg.get("eta_head", 0.0))
    decay = float(cfg.get("decay", 0.025))
    clip_rms = float(cfg.get("clip_rms", 3.0))
    max_row_rel = float(cfg.get("max_row_rel", 0.08))
    max_drift = float(cfg.get("max_drift", 0.15))

    adapt_mlp = eta_mlp > 0.0
    adapt_head = eta_head > 0.0
    do_adapt = (adapt_mlp or adapt_head) and (T > chunk)

    post_mlp_ln = blk.post_mlp_layernorm.detach()
    final_norm = model.norm.detach()

    if not do_adapt:
        out = torch.empty((T, V), dtype=torch.float32, device=dev)
        wg0 = blk.w_gate.weight.detach()
        wu0 = blk.w_up.weight.detach()
        wd0 = blk.w_down.weight.detach()
        wh0 = model.lm_head.weight.detach()
        for a in range(0, T, 4096):
            b = min(a + 4096, T)
            lg, _ = swiglu_head_forward(x_mid[a:b], h_mlp[a:b], wg0, wu0, wd0, post_mlp_ln, final_norm, wh0, eps)
            out[a:b].copy_(lg)
        return out

    gm = grms_map or {}
    wg0 = blk.w_gate.weight.detach().float()
    wu0 = blk.w_up.weight.detach().float()
    wd0 = blk.w_down.weight.detach().float()
    wh0 = model.lm_head.weight.detach().float()

    p_cur: List[torch.Tensor] = []
    p_0: List[torch.Tensor] = []
    p_inv_grms: List[float] = []
    p_lr_scale: List[float] = []
    p_fnorm0: List[float] = []
    p_is_head: List[bool] = []
    head_row_cap = None

    if adapt_mlp:
        wg = wg0.clone().requires_grad_(True)
        wu = wu0.clone().requires_grad_(True)
        wd = wd0.clone().requires_grad_(True)
        for name, pc, p0 in (("w_gate", wg, wg0), ("w_up", wu, wu0), ("w_down", wd, wd0)):
            p_rms = float(p0.square().mean().sqrt().clamp(min=1e-4).item())
            fn0 = float(torch.linalg.matrix_norm(p0).clamp(min=1e-4).item())
            g0 = float(gm.get(name, 1e-3))
            p_cur.append(pc)
            p_0.append(p0)
            p_inv_grms.append(1.0 / max(g0, 1e-8))
            p_lr_scale.append(eta_mlp * p_rms)
            p_fnorm0.append(fn0)
            p_is_head.append(False)
    else:
        wg, wu, wd = wg0, wu0, wd0

    if adapt_head:
        wh = wh0.clone().requires_grad_(True)
        p_rms = float(wh0.square().mean().sqrt().clamp(min=1e-4).item())
        fn0 = float(torch.linalg.matrix_norm(wh0).clamp(min=1e-4).item())
        g0 = float(gm.get("lm_head", 1e-3))
        p_cur.append(wh)
        p_0.append(wh0)
        p_inv_grms.append(1.0 / max(g0, 1e-8))
        p_lr_scale.append(eta_head * p_rms)
        p_fnorm0.append(fn0)
        p_is_head.append(True)
        # Per-row norm cap so rare vocab rows cannot jump violently
        head_row_cap = max_row_rel * torch.linalg.vector_norm(wh0, dim=-1, keepdim=True).clamp(min=1e-4)
    else:
        wh = wh0

    w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)

    # Detach static trunk activations so autograd only differentiates through last SwiGLU + lm_head
    xm_det = x_mid.detach()
    hm_det = h_mlp.detach()

    for a, b, has_rst, rst_pos, w_sum, do_upd in sched:
        L_c = b - a
        if b < T:
            with torch.enable_grad():
                lg_c, _ = swiglu_head_forward(
                    xm_det[a:b], hm_det[a:b], wg, wu, wd, post_mlp_ln, final_norm, wh, eps
                )
                out[a:b].copy_(lg_c.detach())
                if do_upd:
                    lg_loss = lg_c[rst_pos:]
                    tgt_loss = ids_1d[a + 1 + rst_pos : b + 1]
                    w_loss = w_tgt[a + 1 + rst_pos : b + 1]
                    ce = F.cross_entropy(lg_loss, tgt_loss, reduction="none")
                    loss = (ce * w_loss).sum() / float(L_c)
                    grads = torch.autograd.grad(loss, p_cur, allow_unused=True)
                else:
                    grads = None

            with torch.no_grad():
                if do_upd:
                    if has_rst:
                        torch._foreach_copy_(p_cur, p_0)
                    else:
                        dec_eff = decay * min(1.0, w_sum / max(1.0, 0.25 * float(L_c)))
                        if dec_eff > 0.0:
                            torch._foreach_lerp_(p_cur, p_0, dec_eff)

                    for pc, p0, g, inv_g, lr_s, fn0, is_h in zip(
                        p_cur, p_0, grads, p_inv_grms, p_lr_scale, p_fnorm0, p_is_head
                    ):
                        if g is None:
                            continue
                        u = g.float() * inv_g
                        u_rms = float(u.square().mean().sqrt().clamp(min=1e-8).item())
                        sc = min(1.0, clip_rms / u_rms)
                        step = u * (-lr_s * sc)
                        if is_h and head_row_cap is not None:
                            rn = torch.linalg.vector_norm(step, dim=-1, keepdim=True).clamp(min=1e-12)
                            step.mul_(torch.clamp(head_row_cap / rn, max=1.0))
                        pc.add_(step)
                        if max_drift > 0.0:
                            diff = pc - p0
                            dn = float(torch.linalg.matrix_norm(diff).item())
                            lim = max_drift * fn0
                            if dn > lim:
                                pc.copy_(p0 + diff * (lim / dn))
                elif has_rst:
                    torch._foreach_copy_(p_cur, p_0)
        else:
            with torch.no_grad():
                lg_c, _ = swiglu_head_forward(
                    xm_det[a:b], hm_det[a:b], wg, wu, wd, post_mlp_ln, final_norm, wh, eps
                )
                out[a:b].copy_(lg_c)

    return out


def estimate_swiglu_grms(
    model,
    ctok,
    toks,
    offs,
    role_tbl: dict,
    holdout,
    rank: int,
    world: int,
    seed: int,
    chunk: int = 256,
    n_docs_total: int = 16,
) -> Dict[str, float]:
    """Estimate global per-tensor chunk gradient RMS on non-holdout training docs (~1s on 8xH100)."""
    import model as M

    t0 = time.perf_counter()
    device = model.embed.weight.device
    T = model.c["seq_len"]
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        eot_id = int(role_tbl.get("eot_id", -1))
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)

    hold_set = set(holdout)
    avail = [i for i in range(len(offs)) if i not in hold_set and (int(offs[i, 1]) - int(offs[i, 0])) >= chunk * 2]
    if not avail:
        avail = [i for i in range(len(offs)) if i not in hold_set]
    rng = np.random.default_rng((seed, 7171))
    chosen = rng.choice(avail, size=min(n_docs_total, len(avail)), replace=False).tolist()
    my_docs = chosen[rank::world]

    blk = model.layers[-1]
    eps = float(blk.eps)
    wg = blk.w_gate.weight.detach().float().clone().requires_grad_(True)
    wu = blk.w_up.weight.detach().float().clone().requires_grad_(True)
    wd = blk.w_down.weight.detach().float().clone().requires_grad_(True)
    wh = model.lm_head.weight.detach().float().clone().requires_grad_(True)
    post_ln = blk.post_mlp_layernorm.detach()
    fin_ln = model.norm.detach()
    params = [wg, wu, wd, wh]
    names = ["w_gate", "w_up", "w_down", "lm_head"]

    acc_g2 = torch.zeros(4, dtype=torch.float64, device=device)
    acc_cnt = torch.zeros(1, dtype=torch.float64, device=device)

    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
            x_mid, h_mlp = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
                return_last_pre_mlp=True,
            )
            x_mid = x_mid.detach()
            h_mlp = h_mlp.detach()

        w_np, reset_np = compute_ttt_causal_weights(ids_np.tolist(), role_tbl)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        sched = _precompute_chunk_sched(w_np, reset_np, len(ids), chunk)
        # Sample up to 16 active chunks per doc (uniformly strided) for fast, representative RMS
        active = [s for s in sched if s[5] and s[1] < len(ids)]
        if len(active) > 16:
            step_s = max(1, len(active) // 16)
            active = active[::step_s][:16]

        for a, b, has_rst, rst_pos, w_sum, _ in active:
            L_c = b - a
            with torch.enable_grad():
                lg_c, _ = swiglu_head_forward(x_mid[a:b], h_mlp[a:b], wg, wu, wd, post_ln, fin_ln, wh, eps)
                ce = F.cross_entropy(lg_c[rst_pos:], ids[a + 1 + rst_pos : b + 1], reduction="none")
                loss = (ce * w_tgt[a + 1 + rst_pos : b + 1]).sum() / float(L_c)
                grads = torch.autograd.grad(loss, params, allow_unused=True)
            with torch.no_grad():
                for idx_p, g in enumerate(grads):
                    if g is not None:
                        acc_g2[idx_p] += float(g.float().square().mean().item())
                acc_cnt[0] += 1.0

    if world > 1:
        dist.all_reduce(acc_g2)
        dist.all_reduce(acc_cnt)

    cnt = max(1.0, float(acc_cnt.item()))
    grms = {n: round(math.sqrt(max(1e-16, float(acc_g2[i].item()) / cnt)), 8) for i, n in enumerate(names)}
    if rank == 0:
        print(f"[swiglu_ttt grms] chunks={int(cnt)} t={time.perf_counter()-t0:.2f}s grms={grms}", flush=True)
    return grms


def calibrate_swiglu_ttt(
    model,
    pointer,
    ctok,
    toks,
    cats,
    offs,
    role_tbl: dict,
    sids: dict,
    grms_map: Dict[str, float],
    holdout,
    rank: int,
    world: int,
    smoke_mode: bool = False,
) -> Tuple[dict, dict]:
    """Jointly calibrate SwiGLUDynEval + PointerV2 on unseen-repo /data/train holdout docs.
    Precomputes (x_mid, h_mlp, h_static, ptr_state) ONCE per holdout doc, evaluating 13 candidates in <10s!
    """
    import model as M
    from pointer_v2 import call_positions

    t0 = time.perf_counter()
    device = model.embed.weight.device
    T = model.c["seq_len"]
    eot_id = sids["eot"]
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)

    my_docs = list(holdout)[rank::world]

    # Precompute static trunk representations & pointer states ONCE for all holdout docs
    cached = []
    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        # Score the tail 32K window (where most tool_args live, matching dev distribution)
        if hi - lo > T:
            lo = hi - T
        if hi - lo < 4:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        arg_pos_np = np.flatnonzero((tags_np == 6) | (tags_np == 7))
        if len(arg_pos_np) == 0:
            continue
        ids = torch.from_numpy(ids_np).to(device)
        arg_pos = torch.from_numpy(arg_pos_np).to(device=device, dtype=torch.long)
        arg_tgt = ids[arg_pos + 1]
        arg_bytes = float(ctok.pb_lens[ids_np[arg_pos_np + 1]].sum())

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
            x_mid, h_mlp = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
                return_last_pre_mlp=True,
            )
            x_mid = x_mid.detach()
            h_mlp = h_mlp.detach()
            h_static = swiglu_static_hidden(model, x_mid, h_mlp).detach()
            ptr_state = pointer.prepare(ids, h_static, sids) if pointer is not None else None
            all_ix = call_positions(ids, sids["call_en"], sids["call_ex"], eot_id)

        w_np, reset_np = compute_ttt_causal_weights(ids_np.tolist(), role_tbl)
        cached.append((ids, x_mid, h_mlp, h_static, ptr_state, all_ix, arg_pos, arg_tgt, arg_bytes, w_np, reset_np))

    candidates = [
        {"name": "static",         "enabled": False, "chunk": 256, "eta_mlp": 0.0,    "eta_head": 0.0,    "decay": 0.025},
        {"name": "head_lo",        "enabled": True,  "chunk": 256, "eta_mlp": 0.0,    "eta_head": 1.5e-4, "decay": 0.025},
        {"name": "head_mid",       "enabled": True,  "chunk": 256, "eta_mlp": 0.0,    "eta_head": 4.5e-4, "decay": 0.025},
        {"name": "head_hi",        "enabled": True,  "chunk": 256, "eta_mlp": 0.0,    "eta_head": 1.2e-3, "decay": 0.030},
        {"name": "mlp_lo",         "enabled": True,  "chunk": 256, "eta_mlp": 2.5e-4, "eta_head": 0.0,    "decay": 0.025},
        {"name": "mlp_mid",        "enabled": True,  "chunk": 256, "eta_mlp": 7.5e-4, "eta_head": 0.0,    "decay": 0.025},
        {"name": "mlp_hi",         "enabled": True,  "chunk": 256, "eta_mlp": 2.0e-3, "eta_head": 0.0,    "decay": 0.030},
        {"name": "joint_xlo",      "enabled": True,  "chunk": 256, "eta_mlp": 1.5e-4, "eta_head": 1.0e-4, "decay": 0.020},
        {"name": "joint_lo",       "enabled": True,  "chunk": 256, "eta_mlp": 4.0e-4, "eta_head": 2.5e-4, "decay": 0.025},
        {"name": "joint_mid",      "enabled": True,  "chunk": 256, "eta_mlp": 9.0e-4, "eta_head": 5.0e-4, "decay": 0.025},
        {"name": "joint_hi",       "enabled": True,  "chunk": 256, "eta_mlp": 1.8e-3, "eta_head": 9.0e-4, "decay": 0.030},
        {"name": "joint_slowdec",  "enabled": True,  "chunk": 256, "eta_mlp": 6.0e-4, "eta_head": 3.5e-4, "decay": 0.008},
        {"name": "joint_c128",     "enabled": True,  "chunk": 128, "eta_mlp": 4.0e-4, "eta_head": 2.5e-4, "decay": 0.015},
    ]
    if smoke_mode:
        candidates = candidates[:3] + [candidates[8]]

    results = []
    for cand in candidates:
        tc0 = time.perf_counter()
        nll_raw_sum = 0.0
        nll_ptr_sum = 0.0
        bytes_sum = 0.0
        toks_sum = 0.0

        for ids, x_mid, h_mlp, h_static, ptr_state, all_ix, arg_pos, arg_tgt, arg_bytes, w_np, reset_np in cached:
            lg = swiglu_dyn_eval(model, x_mid, h_mlp, ids, w_np, reset_np, grms_map, cand)
            with torch.no_grad():
                nll_raw_sum += float(F.cross_entropy(lg[arg_pos], arg_tgt, reduction="sum").item())
                if pointer is not None and all_ix.numel() > 0:
                    for ix in all_ix.split(128):
                        if ix.numel() > 0:
                            lg[ix] = pointer(ids, h_static, ix, lg[ix], ptr_state)
                nll_ptr_sum += float(F.cross_entropy(lg[arg_pos], arg_tgt, reduction="sum").item())
                bytes_sum += arg_bytes
                toks_sum += float(arg_pos.numel())

        stat_t = torch.tensor([nll_raw_sum, nll_ptr_sum, bytes_sum, toks_sum], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(stat_t)
        nr, np_, nb, nt = [float(x) for x in stat_t.tolist()]
        bpb_raw = (nr / math.log(2.0)) / max(1.0, nb)
        bpb_ptr = (np_ / math.log(2.0)) / max(1.0, nb)
        dt_c = time.perf_counter() - tc0
        results.append({
            "name": cand["name"],
            "bpb_raw": round(bpb_raw, 6),
            "bpb_ptr": round(bpb_ptr, 6),
            "cand": cand,
            "s": round(dt_c, 2),
            "bytes": int(nb),
            "toks": int(nt),
        })

    base_r = results[0]
    best_r = min(results, key=lambda r: r["bpb_ptr"])
    gain = base_r["bpb_ptr"] - best_r["bpb_ptr"]
    if gain >= 0.00025:
        chosen_cfg = dict(best_r["cand"])
    else:
        chosen_cfg = dict(base_r["cand"])
    chosen_cfg["grms"] = dict(grms_map)

    info = {
        "cal_s": round(time.perf_counter() - t0, 2),
        "n_holdout_docs": len(holdout),
        "holdout_arg_bytes": base_r["bytes"],
        "holdout_arg_toks": base_r["toks"],
        "static_raw_bpb": base_r["bpb_raw"],
        "static_ptr_bpb": base_r["bpb_ptr"],
        "ptr_v2_delta": round(base_r["bpb_ptr"] - base_r["bpb_raw"], 6),
        "best_name": best_r["name"],
        "best_raw_bpb": best_r["bpb_raw"],
        "best_ptr_bpb": best_r["bpb_ptr"],
        "ttt_delta_on_ptr": round(best_r["bpb_ptr"] - base_r["bpb_ptr"], 6),
        "total_delta_vs_static": round(best_r["bpb_ptr"] - base_r["bpb_raw"], 6),
        "chosen": chosen_cfg["name"],
        "grid": [
            {"name": r["name"], "raw": r["bpb_raw"], "ptr": r["bpb_ptr"], "d_ptr": round(r["bpb_ptr"] - base_r["bpb_ptr"], 6), "s": r["s"]}
            for r in results
        ],
    }
    if rank == 0:
        print(
            f"[swiglu_ttt cal] t={info['cal_s']:.2f}s docs={len(holdout)} arg_bytes={base_r['bytes']} | "
            f"static_raw={base_r['bpb_raw']:.5f} -> +ptr_v2={base_r['bpb_ptr']:.5f} ({info['ptr_v2_delta']:+.5f}) -> "
            f"+{best_r['name']}={best_r['bpb_ptr']:.5f} (ttt={info['ttt_delta_on_ptr']:+.5f}, tot={info['total_delta_vs_static']:+.5f}) | "
            f"chosen={chosen_cfg['name']}",
            flush=True,
        )
        for g in info["grid"]:
            print(f"  [grid] {g['name']:14s} raw={g['raw']:.5f} ptr={g['ptr']:.5f} d_ptr={g['d_ptr']:+.5f} ({g['s']:.2f}s)", flush=True)
    return chosen_cfg, info
