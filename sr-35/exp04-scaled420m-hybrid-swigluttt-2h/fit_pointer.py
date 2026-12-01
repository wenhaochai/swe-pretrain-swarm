"""8-GPU data-parallel fitting of Semantic SessionPointer stacked directly ON TOP OF 2TS/3TS DynEval logits."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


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
    exclude_docs,
    val_docs,
    out_dir: str,
    dyn_cfg=None,
    head_fisher=None,
    n_iters: int = 160,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    use_ddp = dist.is_initialized() and world > 1
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    V = int(model.c["vocab"])

    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if use_ddp:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda")
    )
    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    et = ctok.token_to_id("<|eot_id|>")
    et_id = -1 if et is None else int(et)

    dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False}
    eta_mlp = float(dyn_cfg.get("eta_mlp", 0.0))
    eta_sum = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
        + eta_mlp
    )
    use_dyn = bool(dyn_cfg.get("enabled", False)) and eta_sum > 0.0
    use_mlp_dyn = use_dyn and (eta_mlp > 0.0) and (model.layers[-1].mlp_dim > 0)
    dyn_chunk = int(dyn_cfg.get("chunk", 128))
    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))

    role_tbl = M.build_vocab_role_tables(
        ctok, V, int(model.c.get("bos_id", M.BOS_ID)), int(model.c.get("eos_id", M.EOS_ID))
    )
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    Wh0 = model.lm_head.weight.detach().float()
    W_act = model.lm_head.weight.detach()
    hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None

    rng = np.random.default_rng((seed, 4321, rank))
    excl_set = set(int(x) for x in exclude_docs)
    val_list = list(val_docs)[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - excl_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    n_train = 4 if smoke_mode else int(n_iters)
    n_rnd_train = 2 if smoke_mode else 3
    n_rnd_val = 2 if smoke_mode else 5
    q_batch = 64 if smoke_mode else 128

    stats = torch.zeros(4, dtype=torch.float64, device=device)
    decay_it = max(1, int(0.75 * n_train))

    for it in range(n_train + len(val_list)):
        train = it < n_train
        doc = int(rng.choice(train_docs)) if train else int(val_list[it - n_train])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(0, hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1, dtype=np.int64)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
            if use_mlp_dyn and len(ids) > dyn_chunk:
                x_mid, h_mlp = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl, return_pre_last_mlp=True,
                )
                w_np, reset_np = M.compute_causal_role_and_reset(
                    ids_np.tolist(), role_tbl, w_think_ident=w_think_ident
                )
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                full_logits, h = M.dyn_logits_from_pre_mlp(
                    model, x_mid, h_mlp, ids, w_tgt, w_np, reset_np, hf_dev, dyn_cfg,
                    bij_lut=bij_lut, return_h=True,
                )
                h = h.detach()
            else:
                h = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                ).detach()
                if use_dyn and len(ids) > dyn_chunk:
                    w_np, reset_np = M.compute_causal_role_and_reset(
                        ids_np.tolist(), role_tbl, w_think_ident=w_think_ident
                    )
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    full_logits = M.dyn_logits_from_h_static(
                        Wh0, h, ids, w_tgt, w_np, reset_np, hf_dev, dyn_cfg, bij_lut=bij_lut
                    )
                else:
                    full_logits = None
                    W_d = W_act.to(h.dtype)

        for _ in range(n_rnd_train if train else n_rnd_val):
            ix = torch.tensor(
                rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)),
                dtype=torch.long, device=device,
            )
            lm = full_logits[ix] if full_logits is not None else (h[ix] @ W_d.t()).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_ddp:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == decay_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                pb_bytes = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats[0] += float(nll.detach().double().sum().item())
                stats[1] += float(base.detach().double().sum().item())
                stats[2] += float(nll.numel())
                stats[3] += pb_bytes

        del full_logits
        if it % 40 == 0 and train and rank == 0:
            print(
                f"[pointer] iter={it}/{n_train} mean_nll={float(nll.detach().mean()):.4f} "
                f"base_nll={float(base.detach().mean()):.4f} stacked_on_dyn={use_dyn}",
                flush=True,
            )

    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    ptr_nll_sum, base_nll_sum, n_toks, n_bytes = [float(x) for x in stats.tolist()]
    ln2 = math.log(2.0)
    base_bpb = (base_nll_sum / max(1.0, n_bytes)) / ln2
    ptr_bpb = (ptr_nll_sum / max(1.0, n_bytes)) / ln2
    gain_bpb = base_bpb - ptr_bpb
    enabled = (gain_bpb > 0.0) or smoke_mode

    info = {
        "enabled": bool(enabled),
        "stacked_on_dyn": bool(use_dyn),
        "train_iters_per_rank": int(n_train),
        "val_tokens": int(round(n_toks)),
        "val_bytes": int(round(n_bytes)),
        "base_bpb": round(base_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[pointer] {info}", flush=True)
        if enabled:
            os.makedirs(out_dir, exist_ok=True)
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))

    return (head.eval() if enabled else None), info
