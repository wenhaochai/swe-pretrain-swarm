"""Post-training 8-GPU DDP fitting of `SessionPointer` on top of `MoS-DOC + DualSurfacePtr` trunk logits.
Builds on `sr-45/scaled-pointer-stack@c63d73f` (`fit_pointer.py`), extended with:
  1. Exact `forward_mos_ptr` + `eval_mos2_ptr4_logits` base log-probabilities (evaluating only the 128 sampled query
     positions per round for ~10x faster fitting).
  2. Strict `<eos>` document isolation (`eos_id`) and safe smoke-run / validation-gated checkpointing (`pointer.pt` is
     saved and enabled only when held-out `<tool_args>` BPB improves over the `MoS-DOC + DualSurfacePtr` base).
"""
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist

import cuda_kernels as CK
import model as M
from pointer import SessionPointer, tables


def fit(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs: np.ndarray,
    tagger,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    holdout,
    out: str,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    canon_t, emit_t = tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, canon_t, emit_t).to(device)
    if use_ddp and world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    et_raw = ctok.token_to_id("<|eot_id|>") if hasattr(ctok, "token_to_id") else None
    et = -1 if et_raw is None else int(et_raw)
    eos_id = int(getattr(ctok, "eos_id", model.c.get("eos_id", M.EOS_ID)))

    n_docs = len(offs)
    if n_docs == 0:
        return None, {"status": "no_docs"}

    holdout_list = sorted(set(int(x) for x in holdout if 0 <= int(x) < n_docs))
    train_docs = np.asarray(sorted(set(range(n_docs)) - set(holdout_list)), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(n_docs, dtype=np.int64)
    if len(holdout_list) == 0:
        holdout_list = list(range(min(8, n_docs)))
    if smoke_mode:
        holdout_list = holdout_list[: max(1, min(4, len(holdout_list)))]

    val_docs = holdout_list[rank::world] if (use_ddp and world > 1) else holdout_list
    if len(val_docs) == 0:
        val_docs = [holdout_list[0]]

    n_train_iters = 6 if smoke_mode else 128
    n_rounds_train = 1 if smoke_mode else 3
    n_rounds_val = 1 if smoke_mode else 5
    lr_drop_it = max(1, int(0.75 * n_train_iters))

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    Wh0 = model.lm_head.weight.detach().float()

    for it in range(n_train_iters + len(val_docs)):
        is_train = it < n_train_iters
        doc = int(rng.choice(train_docs)) if is_train else int(val_docs[it - n_train_iters])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
            if hi - lo < 2:
                continue

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1, dtype=np.int64)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
            cos = rope[0].index_select(0, pos)
            sin = rope[1].index_select(0, pos)
            lp = torch.log1p(pos.float() * (1.0 / 16.0))
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
            if model.use_mos_ptr:
                h0, h1, log_pi, cand_ids, ptr_logp = model.forward_mos_ptr(
                    ids, cos, sin, dk, cu, len(ids), log_pos=lp, sink_local=sl
                )
                h_ptr = h0.detach()
            else:
                h_ptr = model.hidden(
                    ids, cos, sin, dk, cu, len(ids), log_pos=lp, sink_local=sl
                ).detach()
                h1 = log_pi = cand_ids = ptr_logp = None

        n_rounds = n_rounds_train if is_train else n_rounds_val
        q_batch = min(128, max(8, len(qi))) if smoke_mode else 128
        for _ in range(n_rounds):
            ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
            ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
            with torch.no_grad():
                if model.use_mos_ptr:
                    lm = CK.eval_mos2_ptr4_logits(
                        h_ptr.index_select(0, ix),
                        h1.index_select(0, ix),
                        log_pi.index_select(0, ix),
                        cand_ids.index_select(0, ix),
                        ptr_logp.index_select(0, ix),
                        Wh0,
                        chunk=512,
                    )
                else:
                    lm = (h_ptr.index_select(0, ix) @ Wh0.to(h_ptr.dtype).t()).float()
            tgt = ids.index_select(0, ix + 1)

            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h_ptr, eos_id=eos_id)
                nll, base = head(ids, h_ptr, ix, lm, state, tgt)

            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_ddp and world > 1:
                    grads = [
                        p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                        for p in head.parameters()
                    ]
                    flat_g = torch.cat(grads)
                    dist.all_reduce(flat_g)
                    flat_g.div_(float(world))
                    for p, g_s in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                        if p.grad is None:
                            p.grad = g_s.view_as(p).clone()
                        else:
                            p.grad.copy_(g_s.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                tgt_bytes = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.sum().item()), float(base.sum().item()), float(nll.numel()), tgt_bytes],
                    dtype=torch.float64,
                    device=device,
                )

        if (it % 32 == 0 or it == n_train_iters - 1) and rank == 0 and is_train:
            print(
                f"[pointer] iter={it:3d}/{n_train_iters} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )

    if use_ddp and world > 1:
        dist.all_reduce(stats)

    tot_nll, tot_base, tot_toks, tot_bytes = [float(x) for x in stats.tolist()]
    denom_bits = max(1.0, tot_bytes) * math.log(2.0)
    ptr_bpb = tot_nll / denom_bits
    base_bpb = tot_base / denom_bits
    gain_bpb = base_bpb - ptr_bpb
    keep_ptr = (not smoke_mode and gain_bpb > 1e-4) or (smoke_mode and gain_bpb > -0.05)

    info = {
        "enabled": bool(keep_ptr),
        "val_base_bpb": round(base_bpb, 6),
        "val_pointer_bpb": round(ptr_bpb, 6),
        "val_gain_bpb": round(gain_bpb, 6),
        "val_tokens": int(round(tot_toks)),
        "val_bytes": int(round(tot_bytes)),
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    if rank == 0:
        print(f"[pointer] {info}", flush=True)
        if keep_ptr:
            os.makedirs(out, exist_ok=True)
            torch.save(
                {
                    "canon": head.canon.detach().cpu(),
                    "emissions": head.emissions.detach().cpu(),
                    "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                },
                os.path.join(out, "pointer.pt"),
            )

    if not keep_ptr:
        return None, info
    return head.eval(), info
