"""Two-Stage Wolpert (1992) Out-Of-Sample MultiScaleSessionPointer fitting on frozen `(h_final, h_mid)`.

Stage 1: Fits all MultiScaleSessionPointer parameters (`key`, `valkey`, `query`, `controls`, `mix`) on
         in-distribution training sessions (rich dual-depth semantic + 10-order match subspace).
Stage 2: Freezes retrieval projections (`key`, `valkey`, `query`) and recalibrates ONLY the sentinel
         controls + mixer (`controls`, `mix`) on trunk-unseen singleton-repo `ptr_fit_docs` to
         eliminate in-sample trunk overconfidence.
Guard:   Evaluates both Stage 1 and Stage 2 on disjoint unseen-repo `holdout` docs and strictly keeps
         whichever achieves lower unseen `tool_args` BPB.
"""
import copy
import os
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import MultiScaleSessionPointer, tables


def _model_hidden_pair(model, ids, eos_id, rope, et):
    if str(model.c.get("arch", "mhgau")) == "inkling2":
        return model.hidden(ids, return_mid=True)
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
    sl = (~dk) | (ids == et) if et >= 0 else (~dk)
    return model.hidden(
        ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
        log_pos=torch.log1p(pos.float() / 16.0), sink_local=sl,
        return_mid=True,
    )


def _eval_holdout(model, head, ctok, toks, cats, offs, val_docs, rope, et, T, device, world, seed, rank):
    rng = np.random.default_rng((seed, 98765, rank))
    stats = torch.zeros(4, device=device, dtype=torch.float64)
    head.eval()
    eos_id = int(ctok.eos_id)
    with torch.no_grad():
        for doc in val_docs:
            lo, hi = map(int, offs[doc])
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
            if hi - lo < 2:
                continue
            ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
            tags = np.array(cats[lo + 1 : hi])
            qi = np.flatnonzero((tags == 6) | (tags == 7))
            if not len(qi):
                qi = np.arange(len(ids) - 1)
            h, hm = _model_hidden_pair(model, ids, eos_id, rope, et)
            h, hm = h.detach(), hm.detach()
            W = model.lm_head.weight.to(h.dtype)
            state = head.prepare(ids, h, hm, eos_id=eos_id)
            for _ in range(5):
                ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
                lm = (h[ix] @ W.T).float()
                tgt = ids[ix + 1]
                nll, base = head(ids, ix, lm, state, tgt)
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(nll.numel())
                stats[3] += float(ctok.pb_lens[tgt.cpu().numpy()].sum())
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)
    nll_s, base_s, ntok_s, nbyt_s = stats.tolist()
    if nbyt_s > 0.0:
        bpb_ptr = (nll_s / np.log(2.0)) / nbyt_s
        bpb_base = (base_s / np.log(2.0)) / nbyt_s
    else:
        bpb_ptr = float("inf")
        bpb_base = float("inf")
    return bpb_ptr, bpb_base, int(ntok_s), int(nbyt_s)


def _run_stage(
    model, head, params, ctok, toks, cats, offs, doc_pool, rope, et, T, device,
    rank, world, rng, n_iters, lr_init, lr_late, weight_decay, tag, base_temp: float = 1.0,
):
    head.train()
    eos_id = int(ctok.eos_id)
    inv_t = 1.0 / max(1e-4, float(base_temp))
    optim = torch.optim.AdamW(params, lr=lr_init, weight_decay=weight_decay, fused=(device.type == "cuda"))
    for it in range(n_iters):
        doc = int(rng.choice(doc_pool))
        lo, hi = map(int, offs[doc])
        lo += int(rng.integers(max(1, hi - lo - T + 1)))
        hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            h, hm = _model_hidden_pair(model, ids, eos_id, rope, et)
            h, hm = h.detach(), hm.detach()
            W = model.lm_head.weight.to(h.dtype)
        for _ in range(3):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
            lm = (h[ix] @ W.T).float()
            if inv_t != 1.0:
                lm = lm * inv_t
            tgt = ids[ix + 1]
            state = head.prepare(ids, h, hm, eos_id=eos_id)
            nll, base = head(ids, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if world > 1 and dist.is_initialized():
                grad = torch.cat([p.grad.flatten() for p in params if p.grad is not None])
                dist.all_reduce(grad)
                grad.div_(world)
                active_p = [p for p in params if p.grad is not None]
                for p, g in zip(active_p, grad.split([p.numel() for p in active_p])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            if it == int(0.75 * n_iters):
                optim.param_groups[0]["lr"] = lr_late
            optim.step()
        if it % max(1, n_iters // 4) == 0 and rank == 0:
            print(f"[pointer {tag}] iter {it}/{n_iters} mean nll/base {float(nll.detach().mean()):.5f} {float(base.detach().mean()):.5f}", flush=True)


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_iters=128, ptr_fit_docs=None):
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    canon, emissions, gutter_cls, canon_nl_id = tables(ctok, tagger.canon_lut)
    head = MultiScaleSessionPointer(
        dim, canon, emissions, d_ptr=96, gutter_cls=gutter_cls, canon_nl_id=canon_nl_id
    ).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    is_inkling = (str(model.c.get("arch", "mhgau")) == "inkling2")
    rope = None if is_inkling else M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    et = -1 if et is None else int(et)
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    holdout_set = set(int(x) for x in holdout)
    oof_set = set(int(x) for x in (ptr_fit_docs or []))
    s1_docs = np.asarray(sorted(set(range(len(offs))) - holdout_set - oof_set))
    if len(s1_docs) == 0:
        s1_docs = np.arange(len(offs))
    oof_docs = np.asarray(sorted(oof_set)) if len(oof_set) >= 16 else None

    model.eval()
    # Stage 1: Full-corpus dual-depth retrieval + gate fit.
    # When Stage-2 Wolpert OOF docs are available, soften overconfident multi-epoch in-sample
    # base logits (`base_temp=1.40`, cf. sr-39 #e3aa28b) so `mix` gates never collapse to 1.0
    # and `key/valkey/query/controls` receive full retrieval gradients throughout Stage 1.
    has_oof = oof_docs is not None and len(oof_docs) >= 16
    s1_temp = 1.40 if has_oof else 1.0
    all_params = list(head.parameters())
    _run_stage(
        model, head, all_params, ctok, toks, cats, offs, s1_docs, rope, et, T, device,
        rank, world, rng, n_iters=n_iters, lr_init=0.0022, lr_late=0.00065, weight_decay=0.008,
        tag="s1", base_temp=s1_temp,
    )
    bpb_s1, bpb_base, ntok_s, nbyt_s = _eval_holdout(
        model, head, ctok, toks, cats, offs, val, rope, et, T, device, world, seed, rank
    )
    chosen_stage = "stage1_full"
    best_bpb = bpb_s1
    if rank == 0:
        print(
            f"[pointer s1 holdout] bpb_ptr={bpb_s1:.6f} bpb_base={bpb_base:.6f} "
            f"delta={bpb_s1 - bpb_base:+.6f} s1_temp={s1_temp:.2f} toks={ntok_s} bytes={nbyt_s}",
            flush=True,
        )

    # Stage 2: Wolpert OOF gate recalibration on trunk-unseen singleton-repo docs at exact T=1.0,
    # plus Stage 3: Pure-OOS full-parameter fit on trunk-unseen singleton-repo docs at exact T=1.0.
    # Strictly keep whichever arm (s1 / s2_oof / pure_oof) achieves lowest disjoint holdout BPB.
    if has_oof:
        sd_best = copy.deepcopy(head.state_dict())
        for p in (list(head.key.parameters()) + list(head.valkey.parameters()) + list(head.query.parameters())):
            p.requires_grad_(False)
        gate_params = list(head.controls.parameters()) + list(head.mix.parameters())
        n_oof_iters = max(4, min(64, n_iters // 2))
        _run_stage(
            model, head, gate_params, ctok, toks, cats, offs, oof_docs, rope, et, T, device,
            rank, world, rng, n_iters=n_oof_iters, lr_init=0.0015, lr_late=0.0004, weight_decay=0.02,
            tag="s2_oof", base_temp=1.0,
        )
        for p in head.parameters():
            p.requires_grad_(True)
        bpb_s2, _, _, _ = _eval_holdout(
            model, head, ctok, toks, cats, offs, val, rope, et, T, device, world, seed, rank
        )
        if bpb_s2 <= best_bpb + 1e-6:
            chosen_stage = "stage2_wolpert_oof"
            best_bpb = bpb_s2
            sd_best = copy.deepcopy(head.state_dict())
        else:
            chosen_stage = "stage1_kept_over_oof"
        if rank == 0:
            print(
                f"[pointer s2_oof holdout] bpb_s2={bpb_s2:.6f} vs bpb_s1={bpb_s1:.6f} "
                f"oof_gain={bpb_s1 - bpb_s2:+.6f} chosen={chosen_stage} final_delta={best_bpb - bpb_base:+.6f}",
                flush=True,
            )

        # Stage 3: Pure-OOS fresh full-parameter fit directly on trunk-unseen singleton-repo oof_docs
        head_pure = MultiScaleSessionPointer(
            dim,
            head.canon.detach().cpu(),
            head.emissions.detach().cpu(),
            d_ptr=head.d_ptr,
            gutter_cls=head.gutter_cls.detach().cpu(),
            canon_nl_id=head.canon_nl_id,
        ).to(device)
        if world > 1 and dist.is_initialized():
            for p in head_pure.parameters():
                dist.broadcast(p.data, src=0)
        n_pure_iters = max(8, min(96, int(0.75 * n_iters)))
        _run_stage(
            model, head_pure, list(head_pure.parameters()), ctok, toks, cats, offs, oof_docs, rope, et, T, device,
            rank, world, rng, n_iters=n_pure_iters, lr_init=0.0020, lr_late=0.0005, weight_decay=0.015,
            tag="s3_pure_oof", base_temp=1.0,
        )
        bpb_pure, _, _, _ = _eval_holdout(
            model, head_pure, ctok, toks, cats, offs, val, rope, et, T, device, world, seed, rank
        )
        if bpb_pure < best_bpb - 1e-6:
            chosen_stage = "stage3_pure_oof"
            best_bpb = bpb_pure
            sd_best = copy.deepcopy(head_pure.state_dict())
        head.load_state_dict(sd_best)
        del head_pure
        if rank == 0:
            print(
                f"[pointer s3_pure_oof holdout] bpb_pure={bpb_pure:.6f} vs best={best_bpb:.6f} "
                f"chosen={chosen_stage} final_delta={best_bpb - bpb_base:+.6f}",
                flush=True,
            )

    if rank == 0:
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval()
