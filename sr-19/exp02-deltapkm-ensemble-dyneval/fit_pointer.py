"""8-GPU Parallel Fitting of 2-Head 7-Gram 4-Channel `SessionPointer` (`sr-19/exp02`).

Supports fitting directly on `DynEval`-adapted `(h_dyn, logits_dyn)` states so `SessionPointer`
gates calibrate to the exact post-TTA distribution seen during `nanotb.score`, with window-sharded
holdout evaluation (`KNOWN_FAILURES.md` #2).
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def _compute_window_h_and_logits(
    model, ids: torch.Tensor, ids_cpu_list: list, rope, et: int, eos_id: int,
    dyn_cfg: dict = None, head_fisher: torch.Tensor = None, role_tbl: dict = None, bij_lut: torch.Tensor = None,
):
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
    cos = rope[0].index_select(0, pos)
    sin = rope[1].index_select(0, pos)
    lp = torch.log1p(pos.float() * (1.0 / 16.0))
    sink_loc = (~dk) | (ids == et) if et >= 0 else (~dk)

    lr_mlp = float(dyn_cfg.get("lr_mlp", 0.0)) if dyn_cfg else 0.0
    eta_sum = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
        + lr_mlp
    ) if dyn_cfg else 0.0
    use_dyn = (
        bool(dyn_cfg and dyn_cfg.get("enabled", False))
        and eta_sum > 0.0
        and len(ids) > int(dyn_cfg.get("chunk", 256))
        and role_tbl is not None
    )
    if not use_dyn:
        h = model.hidden(
            ids, cos, sin, dk, cu, max(1, len(ids)),
            log_pos=lp, sink_local=sink_loc, n_seqs=1,
        ).detach()
        return h, None

    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
    w_np, reset_np = M.compute_causal_role_and_reset(ids_cpu_list, role_tbl, w_think_ident=w_think_ident)
    w_tgt = torch.from_numpy(w_np).to(device=ids.device, dtype=torch.float32)
    can_mlp = (lr_mlp > 0.0) and (model.layers[-1].mlp is not None) and (model.layers[-1].pkm is None)
    if can_mlp:
        x_pre = model.hidden_pre_last_mlp(
            ids, cos, sin, dk, cu, max(1, len(ids)),
            log_pos=lp, sink_local=sink_loc, n_seqs=1,
        )
        logits_full, h_dyn = M.dyn_logits_and_h(
            model, x_pre, ids, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut,
        )
        return h_dyn.detach(), logits_full.detach()

    h_st = model.hidden(
        ids, cos, sin, dk, cu, max(1, len(ids)),
        log_pos=lp, sink_local=sink_loc, n_seqs=1,
    ).detach()
    Wh0 = model.lm_head.weight.detach().float()
    logits_full = M.dyn_logits_from_h_static(
        Wh0, h_st, ids, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut,
    )
    return h_st, logits_full.detach()


def fit(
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
    n_train_iters: int = 240,
    smoke_mode: bool = False,
    dyn_cfg: dict = None,
    head_fisher: torch.Tensor = None,
    out_filename: str = "pointer.pt",
    max_wall_s: float = 65.0,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    canon_k, em_tbl = tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, canon_k, em_tbl, eos_id=int(ctok.eos_id)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    lr_max, lr_min = 0.0024, 0.00020
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.006, fused=(device.type == "cuda"))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    et_raw = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_raw is None else int(et_raw)
    V = int(model.c["vocab"])
    role_tbl = M.build_vocab_role_tables(ctok, V, ctok.bos_id, ctok.eos_id)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = (
        torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        if bool((bij_np >= 0).any())
        else None
    )

    rng = np.random.default_rng((seed, 4321, rank))
    if smoke_mode:
        n_train_iters = 4
        T_use = min(T, 512)
    else:
        T_use = T

    train_set = sorted(set(range(len(offs))) - set(holdout))
    if not train_set:
        train_set = list(range(len(offs)))
    train_docs = np.asarray(train_set, dtype=np.int64)

    # Window-sharded holdout list sorted longest-first (`KNOWN_FAILURES.md` #2)
    val_windows = []
    S_val = max(1, T_use // 2)
    hold_list = list(holdout)[: (2 if smoke_mode else len(holdout))]
    for doc in hold_list:
        dlo, dhi = int(offs[int(doc), 0]), int(offs[int(doc), 1])
        L_doc = dhi - dlo
        if L_doc < 4:
            continue
        if smoke_mode:
            doc_tags = np.asarray(cats[dlo:dhi])
            arg_rel = np.flatnonzero((doc_tags == 6) | (doc_tags == 7))
            w_lo = max(dlo, min(dhi - T_use, dlo + int(arg_rel[0]) - T_use // 2)) if len(arg_rel) > 0 and L_doc > T_use else dlo
            w_hi = min(dhi, w_lo + T_use)
            val_windows.append((w_hi - w_lo, w_lo, w_hi))
        else:
            pos_w = 0
            while pos_w < L_doc:
                w_lo = dlo + pos_w
                w_hi = min(dhi, w_lo + T_use)
                if w_hi - w_lo >= 16:
                    val_windows.append((w_hi - w_lo, w_lo, w_hi))
                if w_hi >= dhi:
                    break
                pos_w += S_val
    val_windows.sort(key=lambda x: (-x[0], x[1]))
    my_val_wins = val_windows[rank::world]

    n_rounds_tr = 1 if smoke_mode else 4
    n_rounds_val = 1 if smoke_mode else 4
    q_batch = 32 if smoke_mode else 128
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    stop_flag = torch.zeros(1, dtype=torch.int32, device=device)
    W_static = model.lm_head.weight.detach().to(torch.bfloat16 if device.type == "cuda" else torch.float32)

    done_iters = 0
    for it in range(n_train_iters):
        if it > 0 and it % 8 == 0:
            if rank == 0:
                stop_flag[0] = 1 if (time.perf_counter() - t0 >= max_wall_s * 0.78) else 0
            if world > 1 and dist.is_initialized():
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) != 0:
                break

        doc = int(rng.choice(train_docs))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if smoke_mode:
            hi = min(hi, lo + T_use)
        else:
            if hi - lo > T_use:
                lo += int(rng.integers(hi - lo - T_use + 1))
            hi = min(hi, lo + T_use)
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T_use)

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(max(1, len(ids) - 1))

        with torch.no_grad():
            h, logits_full = _compute_window_h_and_logits(
                model, ids, ids_np.tolist(), rope, et, int(ctok.eos_id),
                dyn_cfg=dyn_cfg, head_fisher=head_fisher, role_tbl=role_tbl, bij_lut=bij_lut,
            )

        prog = float(it) / float(max(1, n_train_iters - 1))
        lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        optim.param_groups[0]["lr"] = lr_cur

        for _ in range(n_rounds_tr):
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=len(qi) < q_batch), dtype=torch.long, device=device)
            lm = logits_full.index_select(0, ix) if logits_full is not None else (h[ix] @ W_static.T).float()
            tgt = ids[ix + 1]
            state = head.prepare(ids, h)
            nll, base = head(ids, h, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if world > 1 and dist.is_initialized():
                grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()

        done_iters = it + 1
        if (it % 64 == 0 or it == n_train_iters - 1) and rank == 0:
            print(
                f"[pointer:{out_filename}] it={it}/{n_train_iters} lr={lr_cur:.5f} "
                f"nll={float(nll.detach().mean().item()):.4f} base={float(base.detach().mean().item()):.4f}",
                flush=True,
            )

    head.eval()
    with torch.no_grad():
        for _, lo, hi in my_val_wins:
            if time.perf_counter() - t0 >= max_wall_s:
                break
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            ids = torch.from_numpy(ids_np).to(device)
            tags = np.array(cats[lo + 1 : hi])
            qi = np.flatnonzero((tags == 6) | (tags == 7))
            if not len(qi):
                continue
            h, logits_full = _compute_window_h_and_logits(
                model, ids, ids_np.tolist(), rope, et, int(ctok.eos_id),
                dyn_cfg=dyn_cfg, head_fisher=head_fisher, role_tbl=role_tbl, bij_lut=bij_lut,
            )
            state = head.prepare(ids, h)
            if len(qi) <= q_batch * n_rounds_val:
                ix_all = torch.tensor(qi, dtype=torch.long, device=device)
            else:
                ix_all = torch.tensor(rng.choice(qi, size=q_batch * n_rounds_val, replace=False), dtype=torch.long, device=device)
            for ix in ix_all.split(q_batch):
                lm = logits_full.index_select(0, ix) if logits_full is not None else (h[ix] @ W_static.T).float()
                tgt = ids[ix + 1]
                nll, base = head(ids, h, ix, lm, state, tgt)
                pb_b = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.double().sum().item()), float(base.double().sum().item()), float(nll.numel()), pb_b],
                    dtype=torch.float64, device=device,
                )

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_list = stats.cpu().tolist()
    ln2 = math.log(2.0)
    tot_b = max(1.0, s_list[3])
    ptr_bpb = (s_list[0] / ln2) / tot_b
    trk_bpb = (s_list[1] / ln2) / tot_b
    info = {
        "iters": int(done_iters),
        "tokens": int(round(s_list[2])),
        "bytes": int(round(s_list[3])),
        "trunk_bpb": round(trk_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(trk_bpb - ptr_bpb, 6),
        "dyn_adapted": bool(dyn_cfg and dyn_cfg.get("enabled", False)),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0 and out and out_filename:
        os.makedirs(out, exist_ok=True)
        print(f"[pointer holdout:{out_filename}] {info}", flush=True)
        torch.save(head.state_dict(), os.path.join(out, out_filename))
    return head.eval(), info
