"""Train SessionPointerV2, calibrate 2TS SwiGLU+Head PR-TTT, fit RenderCopyBonus, and fit convex ensemble weights.

All fitting and calibration run strictly on `/data/train` (never touches `/data/dev`).
"""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

import layout as LAY
import model as M
from pointer import SessionPointerV2, tables, call_positions
import pr_ttt as PT
import rendercopy as RC


def _maybe_layout_rotary(model, ids_1d, dk, pos, rope, layout_lut):
    cos = rope[0][pos]
    sin = rope[1][pos]
    if layout_lut is not None:
        cos, sin = LAY.layout_rotary(ids_1d, dk, layout_lut, cos, sin)
    return cos, sin


def fit_pointer(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    holdout,
    out: str,
    n_train_docs: int = 144,
    oos_train_docs=None,
):
    """Fit SessionPointerV2 on disjoint OOS unseen-repo docs (Wolpert stacking) or train docs, validate on holdout."""
    t0 = time.time()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    head = SessionPointerV2(dim, *tables(ctok, tagger.canon_lut), heads=2, hdim=64).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    use_oos = oos_train_docs is not None and len(oos_train_docs) >= 2
    base_lr = 2.5e-3
    min_lr = 4.0e-4
    wd = 2.5e-2 if use_oos else 5e-3
    optim = torch.optim.AdamW(
        head.parameters(),
        lr=base_lr,
        weight_decay=wd,
        fused=(device.type == "cuda"),
    )
    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    layout_lut = (
        LAY.token_layout(ctok.pb).to(device)
        if bool(model.c.get("use_layout_rope", False)) and int(model.c["rope_dim"]) == 32
        else None
    )
    et = ctok.token_to_id("<|eot_id|>")
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_set = set(int(x) for x in holdout)
    val = sorted(holdout_set)[rank::world]
    if use_oos:
        train_docs = np.asarray(sorted(set(int(x) for x in oos_train_docs) - holdout_set), dtype=np.int64)
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - holdout_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    stats = torch.zeros(4, device=device, dtype=torch.float64)
    n_steps = max(1, int(n_train_docs))
    # For OOS stacking, cycle deterministically through shuffled permutations of train_docs so every OOS repo is covered evenly
    oos_order = []
    if use_oos:
        while len(oos_order) < n_steps:
            oos_order.extend(rng.permutation(train_docs).tolist())
    for it in range(n_steps + len(val)):
        is_train = it < n_steps
        if is_train:
            doc = int(oos_order[it]) if use_oos else int(rng.choice(train_docs))
            # Cosine LR decay across training steps
            frac = float(it) / float(max(1, n_steps - 1))
            lr_it = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * frac))
            optim.param_groups[0]["lr"] = lr_it
        else:
            doc = int(val[it - n_steps])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7) | (tags == 9))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))

        role_ids_np, _ = M.compute_causal_roles(ids_np, ctok)
        role_ids = torch.from_numpy(role_ids_np).to(device)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            cos, sin = _maybe_layout_rotary(model, ids, dk, pos, rope, layout_lut)
            h = model.hidden(
                ids,
                cos,
                sin,
                dk,
                cu,
                len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et),
            ).detach()
            W = model.lm_head.weight.float()

        n_rounds = 3 if is_train else 5
        for _ in range(n_rounds):
            q_sz = min(128, len(qi))
            ix_np = rng.choice(qi, size=q_sz, replace=len(qi) < q_sz)
            ix = torch.from_numpy(ix_np.astype(np.int64)).to(device)
            lm = F.linear(h[ix].float(), W)
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, role_ids)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                nb = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.sum()), float(base.sum()), float(nll.numel()), nb],
                    device=device,
                    dtype=torch.float64,
                )
        if it % 40 == 0 and rank == 0 and is_train:
            print(
                f"[pointer_v2{'_oos' if use_oos else ''}] step {it}/{n_steps} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)
    nll_s, base_s, ntok_s, nbyt_s = [float(x) for x in stats.tolist()]
    bpb_ptr = nll_s / max(1.0, nbyt_s) / math.log(2.0)
    bpb_base = base_s / max(1.0, nbyt_s) / math.log(2.0)
    use_ptr = (nll_s < base_s) or (nbyt_s <= 0)
    if rank == 0:
        print(
            f"[pointer_v2{'_oos' if use_oos else ''}] pool={len(train_docs)} holdout bpb_base={bpb_base:.5f} bpb_ptr={bpb_ptr:.5f} "
            f"delta={bpb_ptr - bpb_base:+.5f} toks={int(ntok_s)} wall={time.time() - t0:.1f}s keep={use_ptr}",
            flush=True,
        )
        if use_ptr:
            torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval() if use_ptr else None


def _eval_tool_args_bits(logits: torch.Tensor, ids: torch.Tensor, idx_t: torch.Tensor) -> float:
    """Exact cross-entropy sum in bits on scored tool-args positions `idx_t`."""
    if idx_t.numel() == 0:
        return 0.0
    tot_nats = 0.0
    for i in range(0, idx_t.numel(), 256):
        z = idx_t[i : i + 256]
        lg = logits.index_select(0, z).float()
        tot_nats += float(F.cross_entropy(lg, ids[z + 1], reduction="sum").item())
    return tot_nats / math.log(2.0)


def _flatten_holdout_windows(holdout_texts, ctok, seq_len: int):
    """Pre-flatten all scored holdout windows for balanced `windows[rank::world]` DDP sharding."""
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    windows = []
    tot_bytes = 0.0
    stride = max(1, seq_len // 2)
    for txt in holdout_texts:
        ids_full = ctok.encode(txt)
        if len(ids_full) < 4:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        off = np.asarray(ctok.token_offsets(txt), dtype=np.int64)
        mask = model_output_mask(txt, off, spans)
        tot_bytes += float(span_bytes(txt, spans))
        prev = 0
        for lo in range(0, len(ids_full), stride):
            hi = min(lo + seq_len, len(ids_full))
            s_eff = max(prev, lo + 1)
            prev = hi
            if s_eff < hi:
                scored_orig = np.arange(s_eff, hi, dtype=np.int64)
                scored_orig = scored_orig[mask[scored_orig]]
                if len(scored_orig) > 0:
                    y_np = np.asarray(ids_full[lo:hi], dtype=np.int64)
                    idx = (scored_orig - lo - 1).astype(np.int64)
                    windows.append((y_np, idx))
            if hi >= len(ids_full):
                break
    # Sort longest-first so strided `windows[rank::world]` DDP sharding balances token work evenly across ranks
    windows.sort(key=lambda w: len(w[0]), reverse=True)
    return windows, tot_bytes


@torch.no_grad()
def calibrate_pr_ttt(
    model,
    ctok,
    head_fisher,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    pointer=None,
    smoke_mode: bool = False,
):
    """Window-balanced held-out-train waterfall calibration of 2TS SwiGLU+Head PR-TTT stacked with SessionPointerV2."""
    t0 = time.time()
    base = dict(PT.DEFAULT_PRTTT_CFG)
    if smoke_mode:
        grid = [
            dict(base, enabled=False, name="static"),
            dict(base, enabled=True, chunk_size=64, eta_ultra=0.28, eta_fast=0.34, eta_slow=0.14, gamma_conj=0.14, lr_mlp=0.0, pr_alpha=0.5, name="3ts_sph_conj"),
            dict(base, enabled=True, chunk_size=64, eta_ultra=0.28, eta_fast=0.34, eta_slow=0.14, gamma_conj=0.14, gamma_neg=0.72, r0_pow=0.90, lr_mlp=0.003, pr_alpha=0.5, name="3ts_tilt_both"),
        ]
    else:
        grid = [
            dict(base, enabled=False, name="static"),
            # Clean untitled Spherical-Tangent 2TS/3TS head-only (including exact sr-42 #1 auto/127 winner 2ts_512_mid + strong-trunk xlow)
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.0, eta_fast=0.26, eta_slow=0.10, dec_fast=0.14, dec_slow=0.014, max_rel_tan=0.26, gamma_conj=0.0, lr_mlp=0.0, pr_alpha=0.0, name="2ts_512_xlow"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.0, eta_fast=0.42, eta_slow=0.16, dec_fast=0.14, dec_slow=0.014, max_rel_tan=0.30, gamma_conj=0.0, lr_mlp=0.0, pr_alpha=0.0, name="2ts_512_mid"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.30, eta_fast=0.42, eta_slow=0.18, dec_ultra=0.48, dec_fast=0.15, dec_slow=0.014, max_rel_tan=0.32, gamma_conj=0.14, lr_mlp=0.0, pr_alpha=0.0, name="3ts_512_bal_conj"),
            dict(base, enabled=True, chunk_size=256, eta_ultra=0.26, eta_fast=0.36, eta_slow=0.15, dec_ultra=0.42, dec_fast=0.12, dec_slow=0.010, max_rel_tan=0.30, gamma_conj=0.14, lr_mlp=0.0, pr_alpha=0.0, name="3ts_256_bal_conj"),
            # Joint clean Spherical-Tangent 2TS/3TS lm_head + Layer-(L-1) SwiGLU PR-TTT across chunk=256/512/1024
            dict(base, enabled=True, chunk_size=256, eta_ultra=0.0, eta_fast=0.26, eta_slow=0.10, dec_fast=0.10, dec_slow=0.010, max_rel_tan=0.26, gamma_conj=0.0, lr_mlp=0.002, decay_mlp=0.020, pr_alpha=0.0, name="2ts_both_xlow_c256"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.0, eta_fast=0.26, eta_slow=0.10, dec_fast=0.14, dec_slow=0.014, max_rel_tan=0.26, gamma_conj=0.0, lr_mlp=0.002, decay_mlp=0.038, pr_alpha=0.0, name="2ts_both_xlow_c512"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.0, eta_fast=0.42, eta_slow=0.16, dec_fast=0.14, dec_slow=0.014, max_rel_tan=0.30, gamma_conj=0.0, lr_mlp=0.003, decay_mlp=0.038, pr_alpha=0.0, name="2ts_both_m3_c512"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.0, eta_fast=0.42, eta_slow=0.16, dec_fast=0.14, dec_slow=0.014, max_rel_tan=0.30, gamma_conj=0.0, lr_mlp=0.005, decay_mlp=0.038, pr_alpha=0.0, name="2ts_both_m5_c512"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.30, eta_fast=0.42, eta_slow=0.18, dec_ultra=0.48, dec_fast=0.15, dec_slow=0.014, max_rel_tan=0.32, gamma_conj=0.14, lr_mlp=0.003, decay_mlp=0.038, pr_alpha=0.0, name="3ts_both_m3_c512"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.30, eta_fast=0.42, eta_slow=0.18, dec_ultra=0.48, dec_fast=0.15, dec_slow=0.014, max_rel_tan=0.32, gamma_conj=0.14, lr_mlp=0.005, decay_mlp=0.038, pr_alpha=0.0, name="3ts_both_m5_c512"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.30, eta_fast=0.42, eta_slow=0.18, dec_ultra=0.48, dec_fast=0.15, dec_slow=0.014, max_rel_tan=0.32, gamma_conj=0.14, lr_mlp=0.007, decay_mlp=0.038, pr_alpha=0.0, name="3ts_both_m7_c512"),
            dict(base, enabled=True, chunk_size=512, eta_ultra=0.30, eta_fast=0.42, eta_slow=0.18, dec_ultra=0.48, dec_fast=0.15, dec_slow=0.014, max_rel_tan=0.32, gamma_conj=0.14, lr_mlp=0.005, decay_mlp=0.038, pr_alpha=0.5, name="3ts_both_m5_pr50_c512"),
            dict(base, enabled=True, chunk_size=256, eta_ultra=0.26, eta_fast=0.36, eta_slow=0.15, dec_ultra=0.42, dec_fast=0.12, dec_slow=0.010, max_rel_tan=0.30, gamma_conj=0.14, lr_mlp=0.004, decay_mlp=0.020, pr_alpha=0.0, name="3ts_both_m4_c256"),
            dict(base, enabled=True, chunk_size=1024, eta_ultra=0.0, eta_fast=0.44, eta_slow=0.18, dec_fast=0.26, dec_slow=0.028, max_rel_tan=0.30, gamma_conj=0.0, lr_mlp=0.005, decay_mlp=0.075, pr_alpha=0.0, name="2ts_both_m5_c1024"),
        ]

    n_cfg = len(grid)
    bits_arr = torch.zeros(n_cfg + 1, dtype=torch.float64, device=device)

    windows, tot_bytes = _flatten_holdout_windows(holdout_texts, ctok, seq_len)
    rope = M.rope_tables(seq_len, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    layout_lut = (
        LAY.token_layout(ctok.pb).to(device)
        if bool(model.c.get("use_layout_rope", False)) and int(model.c["rope_dim"]) == 32
        else None
    )
    et = ctok.token_to_id("<|eot_id|>")
    tc_enter = ctok.token_to_id("<tool_call>")
    tc_leave = ctok.token_to_id("</tool_call>")
    last_blk = model.layers[-1]
    has_last_mlp = bool(getattr(last_blk, "mlp_dim", 0) > 0 and last_blk.w_gate is not None)
    W_gate_0 = last_blk.w_gate.weight if has_last_mlp else None
    W_up_0 = last_blk.w_up.weight if has_last_mlp else None
    W_down_0 = last_blk.w_down.weight if has_last_mlp else None
    gamma_p = last_blk.post_mlp_layernorm if has_last_mlp else None
    gamma_f = model.norm
    W_head_0 = model.lm_head.weight
    eps = float(model.c["eps"])
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, int(model.c["vocab"]))
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)

    for wi in range(rank, len(windows), world):
        y_np, idx = windows[wi]
        y_t = torch.from_numpy(y_np).to(device)
        idx_t = torch.from_numpy(idx).to(device)
        role_np, tc_np = M.compute_causal_roles(y_np, ctok)
        role_t = torch.from_numpy(role_np).to(device)
        tc_t = torch.from_numpy(tc_np).to(device)

        cu, _, pos, dk = M.doc_boundaries_and_pos(y_t[None], ctok.eos_id)
        cos, sin = _maybe_layout_rotary(model, y_t, dk, pos, rope, layout_lut)
        x_mid, h_mlp = model.hidden_pre_last_mlp(
            y_t,
            cos,
            sin,
            dk,
            cu,
            len(y_t),
            log_pos=torch.log1p(pos.float() / 16.0),
            sink_local=(~dk) | (y_t == et),
        )
        if has_last_mlp:
            h_static = PT.static_last_mlp_and_norm(
                x_mid, h_mlp, W_gate_0, W_up_0, W_down_0, gamma_p, gamma_f, eps
            )
        else:
            xf = x_mid.float()
            h_static = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * gamma_f.float()).to(x_mid.dtype)

        ptr_state = pointer.prepare(y_t, h_static, role_t) if pointer is not None else None
        cp = call_positions(y_t, tc_enter, tc_leave, et) if pointer is not None else None
        cp_eval = idx_t[torch.isin(idx_t, cp)] if (pointer is not None and cp.numel() > 0) else None

        static_lg = F.linear(h_static.float(), W_head_0.float())
        bits_arr[n_cfg] += _eval_tool_args_bits(static_lg, y_t, idx_t)

        for ci, cfg in enumerate(grid):
            if not cfg["enabled"]:
                lg = static_lg
            else:
                lg = PT.run_pr_ttt(
                    x_mid,
                    h_mlp,
                    y_t,
                    W_gate_0,
                    W_up_0,
                    W_down_0,
                    gamma_p,
                    gamma_f,
                    W_head_0,
                    eps,
                    cfg,
                    role_t,
                    tc_t,
                    head_fisher=head_fisher,
                    bij_lut=bij_lut,
                    return_adapted_h=False,
                )
            if pointer is not None and cp_eval is not None and cp_eval.numel() > 0:
                non_cp = idx_t[~torch.isin(idx_t, cp)]
                b_sum = _eval_tool_args_bits(lg, y_t, non_cp)
                for k0 in range(0, cp_eval.numel(), 256):
                    q = cp_eval[k0 : k0 + 256]
                    l_ptr = pointer(y_t, h_static, q, lg.index_select(0, q), ptr_state)
                    b_sum += float(F.cross_entropy(l_ptr.float(), y_t[q + 1], reduction="sum").item()) / math.log(2.0)
                bits_arr[ci] += b_sum
            else:
                bits_arr[ci] += _eval_tool_args_bits(lg, y_t, idx_t)
            if cfg["enabled"]:
                del lg
        del static_lg, x_mid, h_mlp, h_static, ptr_state

    if use_ddp and dist.is_initialized():
        dist.all_reduce(bits_arr)

    tot_bytes = max(1.0, float(tot_bytes))
    bpb_no_ptr = float(bits_arr[n_cfg].item()) / tot_bytes
    bpbs = [float(bits_arr[i].item()) / tot_bytes for i in range(n_cfg)]
    best_i = int(np.argmin(bpbs))
    if best_i != 0 and (bpbs[0] - bpbs[best_i]) < 1e-4:
        best_i = 0

    best_cfg = dict(grid[best_i])
    info = {
        "holdout_docs": len(holdout_texts),
        "holdout_windows": len(windows),
        "bytes_args": int(tot_bytes),
        "static_no_ptr_bpb": bpb_no_ptr,
        "static_with_ptr_bpb": bpbs[0],
        "best_name": best_cfg["name"],
        "best_bpb": bpbs[best_i],
        "pr_ttt_gain_bpb": bpbs[0] - bpbs[best_i],
        "pointer_gain_bpb": bpb_no_ptr - bpbs[0],
        "wall_s": round(time.time() - t0, 2),
        "all_bpbs": {grid[i]["name"]: round(bpbs[i], 6) for i in range(n_cfg)},
    }
    if rank == 0:
        print(
            f"[pr_ttt_cal] docs={len(holdout_texts)} wins={len(windows)} bytes={int(tot_bytes)} "
            f"no_ptr={bpb_no_ptr:.5f} static+ptr={bpbs[0]:.5f} best={best_cfg['name']}:{bpbs[best_i]:.5f} "
            f"(ptr={bpb_no_ptr - bpbs[0]:+.5f}, pr_ttt={bpbs[0] - bpbs[best_i]:+.5f}) wall={info['wall_s']:.1f}s",
            flush=True,
        )
        for i in range(n_cfg):
            print(f"  [cal {i:2d}] {grid[i]['name']:22s} bpb={bpbs[i]:.6f} (vs static {bpbs[i] - bpbs[0]:+.6f})", flush=True)
    return best_cfg, info


def refit_pointer_on_pr_ttt(
    model,
    ctok,
    head,
    head_fisher,
    pr_ttt_cfg: dict,
    toks,
    cats,
    offs,
    holdout,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    out: str,
    bpb_before: float,
    smoke_mode: bool = False,
    oos_train_docs=None,
):
    """Holdout-gated OOS distribution-matched fine-tuning of SessionPointerV2 on PR-TTT-adapted logits."""
    if head is None or not pr_ttt_cfg.get("enabled", False):
        return head, {"enabled": False}
    t0 = time.time()
    backup_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.train()
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    use_oos = oos_train_docs is not None and len(oos_train_docs) >= 2
    optim = torch.optim.AdamW(
        head.parameters(), lr=8e-4, weight_decay=(1.5e-2 if use_oos else 5e-3), fused=(device.type == "cuda")
    )
    rope = M.rope_tables(seq_len, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    layout_lut = (
        LAY.token_layout(ctok.pb).to(device)
        if bool(model.c.get("use_layout_rope", False)) and int(model.c["rope_dim"]) == 32
        else None
    )
    et = ctok.token_to_id("<|eot_id|>")
    tc_enter = ctok.token_to_id("<tool_call>")
    tc_leave = ctok.token_to_id("</tool_call>")
    last_blk = model.layers[-1]
    has_last_mlp = bool(getattr(last_blk, "mlp_dim", 0) > 0 and last_blk.w_gate is not None)
    W_gate_0 = last_blk.w_gate.weight if has_last_mlp else None
    W_up_0 = last_blk.w_up.weight if has_last_mlp else None
    W_down_0 = last_blk.w_down.weight if has_last_mlp else None
    gamma_p = last_blk.post_mlp_layernorm if has_last_mlp else None
    gamma_f = model.norm
    W_head_0 = model.lm_head.weight
    eps = float(model.c["eps"])
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, int(model.c["vocab"]))
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)

    rng = np.random.default_rng((int(seed), 9876, int(rank)))
    holdout_set = set(int(x) for x in holdout)
    if use_oos:
        train_docs = np.asarray(sorted(set(int(x) for x in oos_train_docs) - holdout_set), dtype=np.int64)
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - holdout_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    n_steps = 4 if smoke_mode else 24
    for it in range(n_steps):
        doc = int(rng.choice(train_docs))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > seq_len:
            lo += int(rng.integers(max(1, hi - lo - seq_len + 1)))
            hi = min(hi, lo + seq_len)
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + seq_len)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7) | (tags == 9))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))
        role_np, tc_np = M.compute_causal_roles(ids_np, ctok)
        role_t = torch.from_numpy(role_np).to(device)
        tc_t = torch.from_numpy(tc_np).to(device)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            cos, sin = _maybe_layout_rotary(model, ids, dk, pos, rope, layout_lut)
            x_mid, h_mlp = model.hidden_pre_last_mlp(
                ids, cos, sin, dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et),
            )
            if has_last_mlp:
                h_static = PT.static_last_mlp_and_norm(
                    x_mid, h_mlp, W_gate_0, W_up_0, W_down_0, gamma_p, gamma_f, eps
                ).detach()
            else:
                xf = x_mid.float()
                h_static = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * gamma_f.float()).to(x_mid.dtype).detach()
            lg_ttt = PT.run_pr_ttt(
                x_mid, h_mlp, ids, W_gate_0, W_up_0, W_down_0, gamma_p, gamma_f, W_head_0,
                eps, pr_ttt_cfg, role_t, tc_t, head_fisher=head_fisher, bij_lut=bij_lut,
            ).float().detach()
            del x_mid, h_mlp

        for _ in range(3):
            q_sz = min(128, len(qi))
            ix_np = rng.choice(qi, size=q_sz, replace=len(qi) < q_sz)
            ix = torch.from_numpy(ix_np.astype(np.int64)).to(device)
            lm = lg_ttt.index_select(0, ix)
            tgt = ids[ix + 1]
            state = head.prepare(ids, h_static, role_t)
            nll, _ = head(ids, h_static, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if use_ddp and dist.is_initialized():
                grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                dist.all_reduce(grad)
                grad.div_(world)
                for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()
        del h_static, lg_ttt

    # Exact holdout gate on identical windows with pr_ttt active
    head.eval()
    windows, tot_bytes = _flatten_holdout_windows(holdout_texts, ctok, seq_len)
    bits_after = torch.zeros(1, dtype=torch.float64, device=device)
    with torch.no_grad():
        for wi in range(rank, len(windows), world):
            y_np, idx = windows[wi]
            y_t = torch.from_numpy(y_np).to(device)
            idx_t = torch.from_numpy(idx).to(device)
            role_np, tc_np = M.compute_causal_roles(y_np, ctok)
            role_t = torch.from_numpy(role_np).to(device)
            tc_t = torch.from_numpy(tc_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(y_t[None], ctok.eos_id)
            cos, sin = _maybe_layout_rotary(model, y_t, dk, pos, rope, layout_lut)
            x_mid, h_mlp = model.hidden_pre_last_mlp(
                y_t, cos, sin, dk, cu, len(y_t),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (y_t == et),
            )
            if has_last_mlp:
                h_static = PT.static_last_mlp_and_norm(
                    x_mid, h_mlp, W_gate_0, W_up_0, W_down_0, gamma_p, gamma_f, eps
                )
            else:
                xf = x_mid.float()
                h_static = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * gamma_f.float()).to(x_mid.dtype)
            lg = PT.run_pr_ttt(
                x_mid, h_mlp, y_t, W_gate_0, W_up_0, W_down_0, gamma_p, gamma_f, W_head_0,
                eps, pr_ttt_cfg, role_t, tc_t, head_fisher=head_fisher, bij_lut=bij_lut,
            )
            cp = call_positions(y_t, tc_enter, tc_leave, et)
            cp_eval = idx_t[torch.isin(idx_t, cp)] if cp.numel() > 0 else None
            if cp_eval is not None and cp_eval.numel() > 0:
                non_cp = idx_t[~torch.isin(idx_t, cp)]
                b_sum = _eval_tool_args_bits(lg, y_t, non_cp)
                ptr_state = head.prepare(y_t, h_static, role_t)
                for k0 in range(0, cp_eval.numel(), 256):
                    q = cp_eval[k0 : k0 + 256]
                    l_ptr = head(y_t, h_static, q, lg.index_select(0, q), ptr_state)
                    b_sum += float(F.cross_entropy(l_ptr.float(), y_t[q + 1], reduction="sum").item()) / math.log(2.0)
                bits_after[0] += b_sum
                del ptr_state
            else:
                bits_after[0] += _eval_tool_args_bits(lg, y_t, idx_t)
            del lg, x_mid, h_mlp, h_static

    if use_ddp and dist.is_initialized():
        dist.all_reduce(bits_after)
    bpb_after = float(bits_after[0].item()) / max(1.0, float(tot_bytes))
    keep = (bpb_after < bpb_before - 5e-5)
    if not keep:
        head.load_state_dict(backup_sd, strict=True)
        head.to(device).eval()
    elif rank == 0:
        torch.save(
            {k: v.cpu() for k, v in head.state_dict().items()},
            os.path.join(out, "pointer.pt"),
        )
    info = {
        "enabled": True,
        "bpb_before": round(float(bpb_before), 6),
        "bpb_after": round(float(bpb_after), 6),
        "delta": round(float(bpb_after - bpb_before), 6),
        "keep": bool(keep),
        "wall_s": round(time.time() - t0, 2),
    }
    if rank == 0:
        print(
            f"[pointer_refit_ttt] before={bpb_before:.5f} after={bpb_after:.5f} "
            f"delta={bpb_after - bpb_before:+.5f} keep={keep} wall={info['wall_s']:.1f}s",
            flush=True,
        )
    return head, info


def fit_rendercopy(
    wrapper,
    ctok,
    train_texts,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    out_dir: str,
    smoke_mode: bool = False,
):
    """Fit `RenderCopyBonus` residual on `train_texts` on top of `wrapper` logits, validate strictly on `holdout_texts`."""
    t0 = time.time()
    bonus = RC.RenderCopyBonus().to(device)
    if use_ddp and dist.is_initialized():
        for p in bonus.parameters():
            dist.broadcast(p.data, src=0)

    # Collect compact per-query candidate summaries on train_texts (each rank processes its shard)
    train_wins, _ = _flatten_holdout_windows(train_texts, ctok, seq_len)
    val_wins, val_bytes = _flatten_holdout_windows(holdout_texts, ctok, seq_len)

    def _extract_examples(win_list):
        xs_lp, xs_max, xs_f, xs_hit = [], [], [], []
        for wi in range(rank, len(win_list), world):
            y_np, idx = win_list[wi]
            qpos, cands, feats = RC.candidates(y_np.tolist(), ctok)
            if len(qpos) == 0:
                continue
            scored_set = set(int(x) for x in idx)
            keep_mask = np.array([int(p) in scored_set for p in qpos], dtype=bool)
            if not keep_mask.any():
                continue
            q_k = qpos[keep_mask]
            c_k = cands[keep_mask]
            f_k = feats[keep_mask]
            y_t = torch.from_numpy(y_np).to(device)
            with torch.no_grad():
                lg = wrapper.logits(y_t[None])[0]  # [T, V] float32
                q_t = torch.from_numpy(q_k).to(device)
                c_t = torch.from_numpy(c_k).to(device)
                lg_q = lg.index_select(0, q_t)
                lse = torch.logsumexp(lg_q, dim=-1, keepdim=True)
                lp_c = lg_q.gather(1, c_t) - lse  # [Q, K]
                max_lp = (lg_q.max(1, keepdim=True).values - lse) / 3.0  # [Q, 1]
                tgt = y_t[q_t + 1]  # [Q]
                lp_tgt = lg_q.gather(1, tgt.unsqueeze(1)).squeeze(1) - lse.squeeze(1)  # [Q]
                valid_f = torch.from_numpy(f_k[:, :, 0] > 0).to(device)
                hit_mask = (c_t == tgt.unsqueeze(1)) & valid_f  # [Q, K]
                xs_lp.append((lp_c.cpu(), lp_tgt.cpu()))
                xs_max.append(max_lp.cpu())
                xs_f.append(torch.from_numpy(f_k))
                xs_hit.append(hit_mask.cpu())
                del lg
        if not xs_f:
            return None
        return (
            torch.cat([a for a, _ in xs_lp], dim=0),
            torch.cat([b for _, b in xs_lp], dim=0),
            torch.cat(xs_max, dim=0),
            torch.cat(xs_f, dim=0),
            torch.cat(xs_hit, dim=0),
        )

    tr_pack = _extract_examples(train_wins)
    va_pack = _extract_examples(val_wins)

    # Exact negative log-likelihood of RenderCopyBonus on extracted candidate rows:
    # Base prob mass = 1.0, extra mass from candidates = sum_k exp(b_k)
    # New Z = 1 + sum_k exp(b_k); if target matches slot k, new p_tgt = (exp(lp_tgt) + exp(b_k)) / Z else exp(lp_tgt) / Z
    def _rc_nll_sum(pack):
        if pack is None:
            return torch.zeros(1, device=device, dtype=torch.float32), 0.0, 0
        lp_c, lp_tgt, max_lp, f_cpu, hit = [x.to(device) for x in pack]
        ff = torch.cat(
            [f_cpu, (lp_c.clamp(min=-24.0) / 6.0).unsqueeze(-1), max_lp.unsqueeze(-1).expand(-1, RC.K, -1)],
            dim=-1,
        )
        b = bonus(ff)  # [Q, K]
        # log Z = log(1 + sum_k exp(b_k)) = logaddexp(0, logsumexp(b, -1))
        log_z = torch.logaddexp(torch.zeros_like(lp_tgt), torch.logsumexp(b, dim=-1))
        # log numerator = log(exp(lp_tgt) + sum_{k: c_k == tgt} exp(b_k))
        b_hit = b.masked_fill(~hit, -1e9)
        log_hit = torch.logsumexp(b_hit, dim=-1)
        has_hit = hit.any(dim=-1)
        log_num = torch.where(has_hit, torch.logaddexp(lp_tgt, log_hit), lp_tgt)
        nll = log_z - log_num
        base_nll = float((-lp_tgt).sum().item())
        return nll.sum(), base_nll, int(lp_tgt.numel())

    optim = torch.optim.AdamW(bonus.parameters(), lr=3e-3, weight_decay=1e-3)
    n_epochs = 40 if smoke_mode else 120
    for ep in range(n_epochs):
        optim.zero_grad(set_to_none=True)
        nll_s, _, cnt = _rc_nll_sum(tr_pack)
        cnt_t = torch.tensor([float(cnt)], device=device, dtype=torch.float64)
        if use_ddp and dist.is_initialized():
            dist.all_reduce(cnt_t)
        tot_cnt = max(1.0, float(cnt_t.item()))
        loss = nll_s / tot_cnt
        if cnt > 0:
            loss.backward()
        if use_ddp and dist.is_initialized():
            for p in bonus.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
        torch.nn.utils.clip_grad_norm_(bonus.parameters(), 2.0)
        optim.step()

    with torch.no_grad():
        val_nll_t, val_base_f, val_cnt = _rc_nll_sum(va_pack)
    v_stats = torch.tensor(
        [float(val_nll_t.item()), float(val_base_f), float(val_cnt)],
        device=device,
        dtype=torch.float64,
    )
    if use_ddp and dist.is_initialized():
        dist.all_reduce(v_stats)
    vn_rc, vn_base, v_q = [float(x) for x in v_stats.tolist()]
    val_bytes = max(1.0, float(val_bytes))
    gain_bpb = (vn_base - vn_rc) / math.log(2.0) / val_bytes
    keep = (gain_bpb >= 1e-4) and (v_q > 0)
    if rank == 0:
        print(
            f"[rendercopy] val_q={int(v_q)} gain_bpb={gain_bpb:+.6f} keep={keep} wall={time.time() - t0:.1f}s",
            flush=True,
        )
        if keep:
            torch.save(bonus.state_dict(), os.path.join(out_dir, "rendercopy.pt"))
    return bonus.eval() if keep else None, {"gain_bpb": float(gain_bpb), "keep": bool(keep), "val_q": int(v_q)}


@torch.no_grad()
def fit_ensemble_weights(
    members,
    ctok,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Exact held-out-train convex probability mixture + per-member temperature optimization.

    Evaluates each member ONCE per holdout window, recording exact target log-probs
    `log_softmax(z_m / tau)[tgt]` over `TEMPS`, then optimizes simplex weights `w` and `tau` on rank 0.
    """
    t0 = time.time()
    M_cnt = len(members)
    temps_grid = [0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12, 1.16]
    t_one_idx = temps_grid.index(1.00)
    T_cnt = len(temps_grid)
    windows, tot_bytes = _flatten_holdout_windows(holdout_texts, ctok, seq_len)

    local_rows = []
    for wi in range(rank, len(windows), world):
        y_np, idx = windows[wi]
        y_t = torch.from_numpy(y_np).to(device)
        idx_t = torch.from_numpy(idx).to(device)
        tgt = y_t[idx_t + 1]
        Q = int(idx_t.numel())
        lp_mat = torch.empty((Q, M_cnt, T_cnt), dtype=torch.float32, device=device)
        for mi, mem in enumerate(members):
            lg = mem.logits(y_t[None])[0]  # [L, V] float32
            lg_q = lg.index_select(0, idx_t)
            for ti, temp in enumerate(temps_grid):
                s_lg = lg_q if temp == 1.0 else (lg_q / temp)
                lse = torch.logsumexp(s_lg, dim=-1)
                lp_mat[:, mi, ti] = s_lg.gather(1, tgt.unsqueeze(1)).squeeze(1) - lse
            del lg, lg_q
        local_rows.append(lp_mat.cpu().numpy())

    local_arr = np.concatenate(local_rows, axis=0) if local_rows else np.zeros((0, M_cnt, T_cnt), dtype=np.float32)
    if use_ddp and dist.is_initialized():
        gathered = [None] * world
        dist.all_gather_object(gathered, local_arr)
        all_lp = np.concatenate([g for g in gathered if len(g) > 0], axis=0)
    else:
        all_lp = local_arr

    tot_bytes = max(1.0, float(tot_bytes))
    member_bpbs = [float(-all_lp[:, mi, t_one_idx].sum() / math.log(2.0) / tot_bytes) for mi in range(M_cnt)]

    # Optimize per-member temperature + convex weights via coordinate search + mirror descent (exact & fast)
    best_temps = [1.0] * M_cnt
    best_weights = [1.0 / M_cnt] * M_cnt
    lp_t = torch.from_numpy(all_lp)  # [N, M, T] on CPU (tiny!)

    # First pick best individual temp per member, then optimize simplex weights, then refine temps
    temp_idx = [t_one_idx] * M_cnt
    for mi in range(M_cnt):
        nlls = [float(-lp_t[:, mi, ti].sum().item()) for ti in range(T_cnt)]
        temp_idx[mi] = int(np.argmin(nlls))

    def _opt_weights(t_indices):
        sel = torch.stack([lp_t[:, mi, t_indices[mi]] for mi in range(M_cnt)], dim=1)  # [N, M]
        logits_w = torch.zeros(M_cnt, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([logits_w], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")
        sel64 = sel.double()

        def closure():
            opt.zero_grad()
            lw = F.log_softmax(logits_w, dim=0)
            loss = -torch.logsumexp(sel64 + lw.unsqueeze(0), dim=1).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            lw = F.log_softmax(logits_w, dim=0)
            tot_nats = float((-torch.logsumexp(sel64 + lw.unsqueeze(0), dim=1)).sum().item())
            w = torch.softmax(logits_w, dim=0).tolist()
        return w, tot_nats / math.log(2.0) / tot_bytes

    best_weights, best_bpb = _opt_weights(temp_idx)
    # 1 pass of coordinate temperature refinement on the joint mixture
    for mi in range(M_cnt):
        for ti in range(T_cnt):
            cand_t = list(temp_idx)
            cand_t[mi] = ti
            w_c, b_c = _opt_weights(cand_t)
            if b_c < best_bpb - 1e-6:
                temp_idx = cand_t
                best_weights = w_c
                best_bpb = b_c
    best_temps = [temps_grid[ti] for ti in temp_idx]

    info = {
        "member_bpbs": [round(x, 6) for x in member_bpbs],
        "ensemble_bpb": round(best_bpb, 6),
        "gain_vs_best_member": round(min(member_bpbs) - best_bpb, 6),
        "weights": [round(float(w), 5) for w in best_weights],
        "temps": best_temps,
        "wall_s": round(time.time() - t0, 2),
    }
    if rank == 0:
        print(
            f"[ensemble] members={info['member_bpbs']} ens={best_bpb:.5f} "
            f"(gain vs best={info['gain_vs_best_member']:+.5f}) "
            f"weights={info['weights']} temps={best_temps} wall={info['wall_s']:.1f}s",
            flush=True,
        )
    return best_weights, best_temps, info
