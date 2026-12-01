"""Train Role-Aware Multi-Head SessionPointerV2 and calibrate Zero-Staleness SwiGLU + lm_head PR-TTT.

All fitting and calibration run strictly on `/data/train` (never touches `/data/dev`).
"""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

import model as M
from pointer import SessionPointerV2, tables, call_positions
import pr_ttt as PT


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
    n_train_docs: int = 160,
):
    """Fit SessionPointerV2 on training docs (excluding holdout), validate on holdout, and save if helpful."""
    t0 = time.time()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    head = SessionPointerV2(dim, *tables(ctok, tagger.canon_lut), heads=2, hdim=64).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(),
        lr=2.5e-3,
        weight_decay=5e-3,
        fused=(device.type == "cuda"),
    )
    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    et = ctok.token_to_id("<|eot_id|>")
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_set = set(int(x) for x in holdout)
    val = sorted(holdout_set)[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - holdout_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    stats = torch.zeros(4, device=device, dtype=torch.float64)
    n_steps = max(1, int(n_train_docs))
    for it in range(n_steps + len(val)):
        is_train = it < n_steps
        doc = int(rng.choice(train_docs)) if is_train else int(val[it - n_steps])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))

        role_ids_np, _ = M.compute_causal_roles(ids_np, ctok)
        role_ids = torch.from_numpy(role_ids_np).to(device)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            h = model.hidden(
                ids,
                rope[0][pos],
                rope[1][pos],
                dk,
                cu,
                len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et),
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        n_rounds = 3 if is_train else 5
        for _ in range(n_rounds):
            q_sz = min(128, len(qi))
            ix_np = rng.choice(qi, size=q_sz, replace=len(qi) < q_sz)
            ix = torch.from_numpy(ix_np.astype(np.int64)).to(device)
            lm = (h[ix] @ W.T).float()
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
                if it == int(0.75 * n_steps):
                    optim.param_groups[0]["lr"] = 7e-4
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
                f"[pointer_v2] step {it}/{n_steps} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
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
            f"[pointer_v2] holdout bpb_base={bpb_base:.5f} bpb_ptr={bpb_ptr:.5f} "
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
    """In-budget held-out-train waterfall calibration of PR-TTT stacked with SessionPointerV2.

    Runs the attention trunk ONCE per holdout window, then sweeps candidate PR-TTT configs
    end-to-end with `SessionPointerV2` stacked on top. Strictly selects argmin held-out `bpb_tool_args`.
    """
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    t0 = time.time()
    base = dict(PT.DEFAULT_PRTTT_CFG)
    if smoke_mode:
        grid = [
            dict(base, enabled=False, name="static"),
            dict(base, enabled=True, chunk_size=64, lr_head=0.06, lr_mlp=0.0, pr_alpha=0.5, name="head_0.06"),
            dict(base, enabled=True, chunk_size=64, lr_head=0.06, lr_mlp=0.003, pr_alpha=0.5, name="both_0.06_0.003"),
        ]
    else:
        grid = [
            dict(base, enabled=False, name="static"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.03, lr_mlp=0.0, decay_head=0.02, pr_alpha=0.5, name="head_0.03"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.07, lr_mlp=0.0, decay_head=0.02, pr_alpha=0.5, name="head_0.07"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.14, lr_mlp=0.0, decay_head=0.02, pr_alpha=0.5, name="head_0.14"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.0, lr_mlp=0.003, decay_mlp=0.03, pr_alpha=0.5, name="mlp_0.003"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.04, lr_mlp=0.0015, decay_head=0.02, decay_mlp=0.03, pr_alpha=0.5, name="both_0.04_0.0015"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.08, lr_mlp=0.003, decay_head=0.02, decay_mlp=0.03, pr_alpha=0.5, name="both_0.08_0.003"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.12, lr_mlp=0.005, decay_head=0.02, decay_mlp=0.03, pr_alpha=0.5, name="both_0.12_0.005"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.08, lr_mlp=0.003, decay_head=0.02, decay_mlp=0.03, pr_alpha=0.75, name="both_0.08_0.003_pr75"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.08, lr_mlp=0.003, decay_head=0.02, decay_mlp=0.03, pr_alpha=0.0, name="both_0.08_0.003_pr0"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.08, lr_mlp=0.003, decay_head=0.01, decay_mlp=0.015, pr_alpha=0.5, name="both_slowdec"),
            dict(base, enabled=True, chunk_size=256, lr_head=0.16, lr_mlp=0.007, decay_head=0.03, decay_mlp=0.04, pr_alpha=0.5, name="both_fast"),
        ]

    n_cfg = len(grid)
    # Row 0..n_cfg-1: end-to-end bits WITH pointer (if present); last slot: static_no_ptr bits + total bytes
    bits_arr = torch.zeros(n_cfg + 2, dtype=torch.float64, device=device)

    rope = M.rope_tables(seq_len, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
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

    for d in range(rank, len(holdout_texts), world):
        txt = holdout_texts[d]
        ids_full = ctok.encode(txt)
        if len(ids_full) < 4:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        off = np.asarray(ctok.token_offsets(txt), dtype=np.int64)
        mask = model_output_mask(txt, off, spans)
        bits_arr[n_cfg + 1] += float(span_bytes(txt, spans))
        stride = max(1, seq_len // 2)
        L_win = seq_len
        prev = 0
        for lo in range(0, len(ids_full), stride):
            hi = min(lo + L_win, len(ids_full))
            s_eff = max(prev, lo + 1)
            prev = hi
            if s_eff < hi:
                scored_orig = np.arange(s_eff, hi, dtype=np.int64)
                scored_orig = scored_orig[mask[scored_orig]]
                if len(scored_orig) > 0:
                    y_np = np.asarray(ids_full[lo:hi], dtype=np.int64)
                    idx = scored_orig - lo - 1
                    y_t = torch.from_numpy(y_np).to(device)
                    idx_t = torch.from_numpy(idx.astype(np.int64)).to(device)
                    role_np, tc_np = M.compute_causal_roles(y_np, ctok)
                    role_t = torch.from_numpy(role_np).to(device)
                    tc_t = torch.from_numpy(tc_np).to(device)

                    cu, _, pos, dk = M.doc_boundaries_and_pos(y_t[None], ctok.eos_id)
                    x_mid, h_mlp = model.hidden_pre_last_mlp(
                        y_t,
                        rope[0][pos],
                        rope[1][pos],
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
                    if pointer is not None and cp.numel() > 0:
                        cp_eval = idx_t[torch.isin(idx_t, cp)]
                    else:
                        cp_eval = None

                    static_lg = F.linear(h_static, W_head_0.to(h_static.dtype))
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
            if hi >= len(ids_full):
                break

    if use_ddp and dist.is_initialized():
        dist.all_reduce(bits_arr)

    tot_bytes = max(1.0, float(bits_arr[n_cfg + 1].item()))
    bpb_no_ptr = float(bits_arr[n_cfg].item()) / tot_bytes
    bpbs = [float(bits_arr[i].item()) / tot_bytes for i in range(n_cfg)]
    best_i = int(np.argmin(bpbs))
    # Require >= 0.0001 BPB improvement over static (index 0) to enable PR-TTT
    if best_i != 0 and (bpbs[0] - bpbs[best_i]) < 1e-4:
        best_i = 0

    best_cfg = dict(grid[best_i])
    info = {
        "holdout_docs": len(holdout_texts),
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
            f"[pr_ttt_cal] docs={len(holdout_texts)} bytes={int(tot_bytes)} "
            f"no_ptr={bpb_no_ptr:.5f} static+ptr={bpbs[0]:.5f} best={best_cfg['name']}:{bpbs[best_i]:.5f} "
            f"(ptr={bpb_no_ptr - bpbs[0]:+.5f}, pr_ttt={bpbs[0] - bpbs[best_i]:+.5f}) wall={info['wall_s']:.1f}s",
            flush=True,
        )
        for i in range(n_cfg):
            print(f"  [cal {i:2d}] {grid[i]['name']:22s} bpb={bpbs[i]:.6f} (vs static {bpbs[i] - bpbs[0]:+.6f})", flush=True)
    return best_cfg, info
