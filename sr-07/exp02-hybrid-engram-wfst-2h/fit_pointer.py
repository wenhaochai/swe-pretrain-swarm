"""Fast 8-GPU Distributed Training & Exact Holdout BPB Evaluation for `WFSTSessionPointer` (`sr-07/exp02`)."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
from wfst_pointer import SessionPointer, tables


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
    pointer_mode: str = "wfst5",
    train_iters: int = 224,
    smoke_mode: bool = False,
    oos_docs=None,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    if pointer_mode == "none":
        return None, {"enabled": False, "mode": "none", "fit_s": 0.0}

    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    eos_id = int(ctok.eos_id)
    bos_id = int(ctok.bos_id)
    use_bos_align = bool(model.c.get("use_bos_align", True))

    keys_lut, gutter_mask, nl_indent_raw, emissions = tables(ctok, tagger.canon_lut, mode=pointer_mode)
    head = SessionPointer(
        dim, keys_lut, gutter_mask, nl_indent_raw, emissions, mode=pointer_mode, eos_id=eos_id
    ).to(device)

    use_ddp = dist.is_initialized() and world > 1
    if use_ddp:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    lr_max = 2.4e-3
    lr_min = 2.0e-4
    optim = torch.optim.AdamW(
        head.parameters(), lr=lr_max, weight_decay=0.005, fused=(device.type == "cuda")
    )
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    et_id = -1 if et is None else int(et)

    n_iters = 6 if (smoke_mode or device.type != "cuda") else int(train_iters)
    n_sub = 2 if (smoke_mode or device.type != "cuda") else 4
    q_batch = 64 if (smoke_mode or device.type != "cuda") else 160

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    hold_set = set(int(x) for x in holdout)
    oos_set = set(int(x) for x in (oos_docs or ())) - hold_set
    val = sorted(hold_set)[rank::max(1, world)]
    all_train = sorted(set(range(len(offs))) - hold_set - oos_set)
    if not all_train:
        all_train = list(range(len(offs)))
    train_docs = np.asarray(all_train, dtype=np.int64)
    oos_arr = np.asarray(sorted(oos_set), dtype=np.int64) if oos_set else train_docs

    W = model.lm_head.weight.detach()
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)

    # 1. Distributed training over diverse 32K windows + Out-of-Sample Stacking (`Wolpert 1992`) on `oos_arr`
    head.train()
    for it in range(n_iters):
        t_prog = it / float(max(1, n_iters - 1))
        lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * t_prog))
        optim.param_groups[0]["lr"] = lr_cur

        use_oos_now = (len(oos_arr) > 0) and (t_prog >= 0.70 or float(rng.random()) < 0.50)
        pool = oos_arr if use_oos_now else train_docs
        doc = int(rng.choice(pool))
        doc_lo, doc_hi = int(offs[doc][0]), int(offs[doc][1])
        span = doc_hi - doc_lo
        if span <= 2:
            doc_lo, doc_hi = int(offs[0][0]), int(offs[0][1])
            span = doc_hi - doc_lo
        lo = doc_lo + int(rng.integers(max(1, span - T + 1)))
        hi = min(doc_hi, lo + T)

        ids_np = np.array(toks[lo:hi], dtype=np.int64, copy=True)
        if use_bos_align and lo > doc_lo and len(ids_np) >= 2:
            ids_np[0] = bos_id
        ids = torch.from_numpy(ids_np).to(device)

        tags = np.asarray(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids_np) - 1))

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            h = model.hidden(
                ids,
                rope[0][pos],
                rope[1][pos],
                dk,
                cu,
                len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et_id),
            ).detach()
            pred, doc_id, hashes, emissions_seq = head.prepare_static(ids)

        for _ in range(n_sub):
            pick = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
            ix = torch.as_tensor(pick, dtype=torch.long, device=device)
            with torch.no_grad():
                lm = (h.index_select(0, ix) @ W.to(h.dtype).T).float()
                tgt = ids.index_select(0, ix + 1)

            keys = head.prepare_keys(h, pred)
            state = (keys, doc_id, hashes, emissions_seq)
            nll, base = head(ids, h, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if use_ddp:
                flat_g = torch.cat([p.grad.reshape(-1) for p in head.parameters()])
                dist.all_reduce(flat_g)
                flat_g.mul_(1.0 / float(world))
                for p, g in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()

        if rank == 0 and (it == 0 or (it + 1) % 64 == 0 or it + 1 == n_iters):
            print(
                f"[wfst_pointer:{pointer_mode}] step {it+1}/{n_iters} lr={lr_cur:.5f} "
                f"batch_nll={float(nll.detach().mean().item()):.4f} base_nll={float(base.detach().mean().item()):.4f}",
                flush=True,
            )

    # 2. Exact deterministic evaluation over all tool_args tokens in unseen-repo holdout windows
    head.eval()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.no_grad():
        for doc in val:
            doc_lo, doc_hi = int(offs[doc][0]), int(offs[doc][1])
            if doc_hi - doc_lo < 4:
                continue
            # Score tail 32K window where long-range copy & synthesis dominate
            lo = max(doc_lo, doc_hi - T)
            hi = doc_hi
            ids_np = np.array(toks[lo:hi], dtype=np.int64, copy=True)
            if use_bos_align and lo > doc_lo and len(ids_np) >= 2:
                ids_np[0] = bos_id
            tags = np.asarray(cats[lo + 1 : hi])
            qi = np.flatnonzero((tags == 6) | (tags == 7))
            if len(qi) == 0:
                continue

            ids = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            h = model.hidden(
                ids,
                rope[0][pos],
                rope[1][pos],
                dk,
                cu,
                len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et_id),
            ).detach()
            state = head.prepare(ids, h)
            for s0 in range(0, len(qi), 256):
                q_chunk = qi[s0 : s0 + 256]
                ix = torch.as_tensor(q_chunk, dtype=torch.long, device=device)
                lm = (h.index_select(0, ix) @ W.to(h.dtype).T).float()
                tgt = ids.index_select(0, ix + 1)
                nll, base = head(ids, h, ix, lm, state, tgt)
                tgt_np = ids_np[q_chunk + 1]
                n_bytes = int(pb_lens[tgt_np].sum())
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(len(q_chunk))
                stats[3] += float(n_bytes)

    if use_ddp:
        dist.all_reduce(stats)

    tot_nll, tot_base, tot_toks, tot_bytes = [float(x) for x in stats.cpu().tolist()]
    denom = max(1.0, tot_bytes) * math.log(2.0)
    ptr_bpb = tot_nll / denom
    base_bpb = tot_base / denom
    delta_bpb = ptr_bpb - base_bpb
    fit_s = time.perf_counter() - t0
    keep_ptr = smoke_mode or (tot_bytes <= 0) or (math.isfinite(delta_bpb) and delta_bpb <= -0.00005)

    info = {
        "enabled": bool(keep_ptr),
        "mode": pointer_mode,
        "n_oos_docs": int(len(oos_set)),
        "holdout_base_bpb": round(base_bpb, 6),
        "holdout_ptr_bpb": round(ptr_bpb, 6),
        "holdout_delta_bpb": round(delta_bpb, 6),
        "holdout_tokens": int(round(tot_toks)),
        "holdout_bytes": int(round(tot_bytes)),
        "fit_s": round(fit_s, 2),
    }
    if not keep_ptr:
        if rank == 0:
            print(
                f"[wfst_pointer holdout REJECTED] mode={pointer_mode} base_bpb={base_bpb:.5f} -> ptr_bpb={ptr_bpb:.5f} "
                f"(delta={delta_bpb:+.5f} BPB, fit_s={fit_s:.2f}s)",
                flush=True,
            )
        return None, info
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        torch.save(
            {"mode": pointer_mode, "state_dict": head.state_dict()},
            os.path.join(out, "pointer.pt"),
        )
        print(
            f"[wfst_pointer holdout] mode={pointer_mode} oos={len(oos_set)} base_bpb={base_bpb:.5f} -> ptr_bpb={ptr_bpb:.5f} "
            f"(delta={delta_bpb:+.5f} BPB on {int(tot_bytes):,} bytes, fit_s={fit_s:.2f}s)",
            flush=True,
        )
    return head, info
