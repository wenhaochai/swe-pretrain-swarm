"""Distributed 8-GPU trainer for SessionPointerV2 stacked on TTT-adapted (or static) hidden states."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from deep_mlp_ttt import dyn_swiglu_head_eval
from pointer_v2 import SessionPointerV2, tables_v2


def _eval_doc_states(
    model,
    ids: torch.Tensor,
    ids_list: list,
    rope,
    eos_id: int,
    eot_id: int,
    role_tbl: dict,
    head_fisher: torch.Tensor,
    mlp_v_chunk: dict,
    dyn_cfg: dict,
    bij_lut: torch.Tensor,
):
    """Produces (h_eff, logits_eff) for a single window using the exact configured TTT (or static)."""
    device = ids.device
    T = len(ids)
    with torch.no_grad():
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
        cos = rope[0].index_select(0, pos)
        sin = rope[1].index_select(0, pos)
        lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
        sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)

    use_ttt = (
        bool(dyn_cfg.get("enabled", False))
        and (
            float(dyn_cfg.get("lr_mlp", 0.0)) > 0.0
            or float(dyn_cfg.get("eta_ultra", 0.0))
            + float(dyn_cfg.get("eta_fast", 0.0))
            + float(dyn_cfg.get("eta_slow", 0.0))
            > 0.0
        )
        and T > int(dyn_cfg.get("chunk", 128))
    )

    if not use_ttt:
        with torch.no_grad():
            h = model.hidden(ids, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sl).detach()
            return h, None

    with torch.no_grad():
        x_mid, h_mlp = model.hidden(
            ids, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sl, return_pre_final_mlp=True
        )
    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
    w_np, reset_np = M.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think_ident)
    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
    logits_all, h_eff = dyn_swiglu_head_eval(
        model, x_mid, h_mlp, ids, w_tgt, w_np, reset_np,
        head_fisher, mlp_v_chunk, dyn_cfg, bij_lut=bij_lut, return_hidden=True,
    )
    return h_eff.detach(), logits_all.detach()


def fit_pointer_v2(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    role_tbl: dict,
    head_fisher: torch.Tensor,
    mlp_v_chunk: dict,
    dyn_cfg: dict,
    bij_lut: torch.Tensor,
    rank: int,
    world: int,
    seed: int,
    holdout_docs: list,
    out_dir: str,
    n_iters: int = 120,
    q_per_round: int = 192,
    rounds_train: int = 4,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        et_tmp = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if et_tmp is None else int(et_tmp)

    canon, emissions = tables_v2(ctok, tagger.canon_lut)
    head = SessionPointerV2(dim, canon, emissions, key_dim=96).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    if smoke_mode:
        n_iters = min(n_iters, 8)
        rounds_train = 1

    base_lr = 2.5e-3
    min_lr = 2.5e-4
    optim = torch.optim.AdamW(
        head.parameters(), lr=base_lr, weight_decay=5e-3, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    rng = np.random.default_rng((int(seed), 634321, int(rank)))

    hold_set = set(int(x) for x in holdout_docs)
    train_docs = np.asarray([i for i in range(len(offs)) if i not in hold_set], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)
    val_docs = list(holdout_docs)[rank::world]

    W_static_dt = model.lm_head.weight.detach()
    stats = torch.zeros(4, dtype=torch.float64, device=device)

    for it in range(n_iters + len(val_docs)):
        is_train = it < n_iters
        if is_train:
            doc = int(train_docs[int(rng.integers(len(train_docs)))])
        else:
            doc = int(val_docs[it - n_iters])

        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))

        h_eff, logits_all = _eval_doc_states(
            model, ids, ids_np.tolist(), rope, eos_id, eot_id,
            role_tbl, head_fisher, mlp_v_chunk, dyn_cfg, bij_lut,
        )
        W_dt = W_static_dt.to(h_eff.dtype)

        if is_train:
            prog = float(it) / float(max(1, n_iters - 1))
            lr_cur = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]["lr"] = lr_cur

        n_rnds = rounds_train if is_train else 5
        for _ in range(n_rnds):
            ix_np = rng.choice(qi, size=q_per_round, replace=(len(qi) < q_per_round))
            ix = torch.from_numpy(ix_np.astype(np.int64)).to(device)
            if logits_all is not None:
                lm = logits_all.index_select(0, ix)
            else:
                lm = (h_eff.index_select(0, ix) @ W_dt.t()).float()
            tgt = ids.index_select(0, ix + 1)
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h_eff, eos_id=eos_id)
                nll, base = head(ids, h_eff, ix, lm, state, target=tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                    grad.div_(float(world))
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                b_cnt = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats[0] += float(nll.detach().double().sum().item())
                stats[1] += float(base.detach().double().sum().item())
                stats[2] += float(nll.numel())
                stats[3] += b_cnt

        if is_train and (it % 40 == 0 or it == n_iters - 1) and rank == 0:
            print(
                f"[pointer_v2] it={it}/{n_iters} nll={float(nll.mean()):.4f} base={float(base.mean()):.4f} "
                f"lr={optim.param_groups[0]['lr']:.5f} t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    ln2 = math.log(2.0)
    tot_nll, tot_base, tot_toks, tot_bytes = [float(x) for x in stats.tolist()]
    ptr_bpb = (tot_nll / ln2) / max(1.0, tot_bytes)
    base_bpb = (tot_base / ln2) / max(1.0, tot_bytes)
    delta_bpb = ptr_bpb - base_bpb
    fit_s = time.perf_counter() - t0
    use_ptr = bool(tot_bytes <= 0.0 or delta_bpb < -0.0001)

    ptr_info = {
        "enabled": use_ptr,
        "key_dim": int(head.key_dim),
        "n_views": int(head.N_VIEWS),
        "fit_s": round(fit_s, 2),
        "val_tokens": int(round(tot_toks)),
        "val_bytes": int(round(tot_bytes)),
        "val_base_bpb": round(base_bpb, 6),
        "val_ptr_bpb": round(ptr_bpb, 6),
        "val_delta_bpb": round(delta_bpb, 6),
    }
    if rank == 0:
        print(
            f"[pointer_v2 holdout] base_bpb={base_bpb:.5f} ptr_bpb={ptr_bpb:.5f} "
            f"delta={delta_bpb:+.5f} enabled={use_ptr} bytes={int(tot_bytes)} fit_s={fit_s:.1f}s",
            flush=True,
        )
        if use_ptr:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer_v2.pt"))
    return head.eval(), ptr_info
