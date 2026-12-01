"""Fast 8-GPU DDP Wolpert 2-Stage OOS fitting of SessionPointer v2.

Stage 1: Fits full SessionPointer (`key`, `valkey`, `query`, `controls`, `mix`) on diverse `train_docs`
         (excluding `holdout` and unseen `fit_docs`) so high-dim Q/K projections never overfit.
Stage 2: Freezes `key`, `valkey`, `query`, `controls[0]` and refines ONLY the tiny calibration head
         (`controls[-1]` + `mix`, ~3.4K params) on unseen-repo `fit_docs` so LM-vs-pointer mixture
         calibration reflects true out-of-sample LM confidence, keeping Stage 2 iff holdout improves.
"""
import copy
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def _sync_grads(params, world: int):
    if world <= 1:
        return
    valid = [p for p in params if p.grad is not None]
    if not valid:
        return
    grad = torch.cat([p.grad.flatten() for p in valid])
    dist.all_reduce(grad)
    grad.div_(world)
    for p, g in zip(valid, grad.split([p.numel() for p in valid])):
        p.grad.copy_(g.view_as(p))


def _eval_holdout(head, model, ctok, toks, cats, offs, rope, et, val_docs, T, device, world, seed):
    rng = np.random.default_rng((seed, 9876))
    stats = torch.zeros(4, device=device)
    head.eval()
    for doc in val_docs:
        lo, hi = map(int, offs[int(doc)])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            continue
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sink_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
            h, h_mid = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sink_loc,
                return_mid=True,
            )
            h = h.detach()
            h_mid = h_mid.detach()
            W = model.lm_head.weight.to(h.dtype)
            state = head.prepare(ids, h, h_mid, eos_id=ctok.eos_id)
            for _ in range(5):
                ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device, dtype=torch.long)
                lm = (h[ix] @ W.T).float()
                tgt = ids[ix + 1]
                nll, base = head(ids, h, ix, lm, state, tgt)
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device, dtype=torch.float32),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device, dtype=torch.float32),
                ))
    if world > 1:
        dist.all_reduce(stats)
    s_nll, s_base, s_tok, s_byt = stats.tolist()
    ln2 = math.log(2.0)
    return s_nll / max(1.0, s_byt) / ln2, s_base / max(1.0, s_byt) / ln2, int(s_tok), int(s_byt)


def _train_stage(
    head, params, model, ctok, toks, cats, offs, rope, et, doc_pool, T, device, rank, world,
    seed_salt: int, n_iters: int, lr: float, wd: float, tag: str,
):
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=(device.type == "cuda"))
    rng = np.random.default_rng((seed_salt, rank))
    head.train()
    for it in range(n_iters):
        doc = int(rng.choice(doc_pool))
        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sink_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
            h, h_mid = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sink_loc,
                return_mid=True,
            )
            h = h.detach()
            h_mid = h_mid.detach()
            W = model.lm_head.weight.to(h.dtype)

        for _ in range(3):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device, dtype=torch.long)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            state = head.prepare(ids, h, h_mid, eos_id=ctok.eos_id)
            nll, base = head(ids, h, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            _sync_grads(params, world)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            if it == int(n_iters * 0.72):
                optim.param_groups[0]["lr"] = lr * 0.30
            optim.step()
        if it % max(1, min(40, n_iters // 2)) == 0 and rank == 0:
            print(
                f"[pointer_v2 {tag}] it={it}/{n_iters} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_iters: int = 140, fit_docs=None):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    et = ctok.token_to_id("<|eot_id|>")
    et = -1 if et is None else int(et)

    hold_set = set(int(d) for d in holdout)
    oos_set = set(int(d) for d in fit_docs) - hold_set if (fit_docs is not None and len(fit_docs) >= 8) else set()
    stage1_docs = np.asarray(sorted(set(range(len(offs))) - hold_set - oos_set), dtype=np.int64)
    if len(stage1_docs) == 0:
        stage1_docs = np.asarray(sorted(set(range(len(offs))) - hold_set), dtype=np.int64)
    if len(stage1_docs) == 0:
        stage1_docs = np.arange(len(offs), dtype=np.int64)
    oos_docs = np.asarray(sorted(oos_set), dtype=np.int64)
    val_docs = list(holdout)[rank::world]

    # Stage 1: Full projection + gate training on diverse train_docs (prevents Q/K overfitting)
    all_params = list(head.parameters())
    _train_stage(
        head, all_params, model, ctok, toks, cats, offs, rope, et, stage1_docs, T, device, rank, world,
        seed_salt=(seed * 31 + 4321), n_iters=n_iters, lr=0.0022, wd=0.005, tag=f"S1_train({len(stage1_docs)})",
    )
    bpb_s1, bpb_base, s_tok, s_byt = _eval_holdout(
        head, model, ctok, toks, cats, offs, rope, et, val_docs, T, device, world, seed
    )
    best_bpb = bpb_s1
    best_stage = "S1"

    # Stage 2 (Wolpert OOS): Freeze Q/K/controls[0], refine ONLY tiny calibration head (controls[-1] + mix) on unseen oos_docs
    if len(oos_docs) >= 8:
        s1_state = copy.deepcopy(head.state_dict())
        gate_params = list(head.controls[-1].parameters()) + list(head.mix.parameters())
        gate_ids = {id(p) for p in gate_params}
        for p in head.parameters():
            p.requires_grad_(id(p) in gate_ids)
        n_s2 = max(12, min(40, n_iters // 3))
        _train_stage(
            head, gate_params, model, ctok, toks, cats, offs, rope, et, oos_docs, T, device, rank, world,
            seed_salt=(seed * 37 + 8765), n_iters=n_s2, lr=0.0015, wd=0.01, tag=f"S2_oos_gate({len(oos_docs)})",
        )
        for p in head.parameters():
            p.requires_grad_(True)
        bpb_s2, _, _, _ = _eval_holdout(
            head, model, ctok, toks, cats, offs, rope, et, val_docs, T, device, world, seed
        )
        if bpb_s2 < bpb_s1:
            best_bpb = bpb_s2
            best_stage = "S2_oos_gate"
        else:
            head.load_state_dict(s1_state)
        if rank == 0:
            print(
                f"[pointer_v2 wolpert] S1={bpb_s1:.5f} S2_oos_gate={bpb_s2:.5f} kept={best_stage} "
                f"(d_s2={bpb_s2 - bpb_s1:+.5f})",
                flush=True,
            )

    if rank == 0:
        print(
            f"[pointer_v2 holdout] stage={best_stage} base_bpb={bpb_base:.5f} ptr_bpb={best_bpb:.5f} "
            f"delta={best_bpb - bpb_base:+.5f} toks={s_tok} bytes={s_byt} wall={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval()
