"""Fast 8-GPU DDP Wolpert 2-Stage OOS fitting of SessionPointer v3.1 (Multi-Token `cat -n` Gutter Jump)
for `InklingVarLoop` (supports single-pass and free multi-depth self-ensemble `eval_plan`)."""
import copy
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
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


def _base_lm_at_ix(mp: dict, ix: torch.Tensor, W: torch.Tensor, eval_passes, eval_log_w, eval_temps):
    if len(eval_passes) == 1:
        h = mp[eval_passes[0]]["h"]
        lg = (h.index_select(0, ix) @ W.t()).float()
        if abs(eval_temps[0] - 1.0) > 1e-5:
            lg = lg * (1.0 / eval_temps[0])
        return lg
    acc = None
    for p, lw, temp in zip(eval_passes, eval_log_w, eval_temps):
        lg = (mp[p]["h"].index_select(0, ix) @ W.t()).float()
        if abs(temp - 1.0) > 1e-5:
            lg = lg * (1.0 / temp)
        lp = F.log_softmax(lg, dim=-1) + lw
        acc = lp if acc is None else torch.logaddexp(acc, lp)
    return acc


def _parse_plan(model, eval_plan):
    plan = dict(eval_plan) if eval_plan else {}
    passes = [int(p) for p in plan.get("passes", [int(model.c.get("loop_num_passes", 3))])]
    weights = np.maximum(np.asarray(plan.get("weights", [1.0] * len(passes)), dtype=np.float64), 1e-8)
    weights = weights / weights.sum()
    log_w = [float(math.log(x)) for x in weights]
    temps = [max(0.25, float(t)) for t in plan.get("temps", [1.0] * len(passes))]
    return passes, log_w, temps, max(passes)


def _eval_holdout(head, model, ctok, toks, cats, offs, val_docs, T, device, world, seed, plan_tuple):
    eval_passes, eval_log_w, eval_temps, prim_p = plan_tuple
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
        qi = np.flatnonzero((tags == 6) | (tags == 7) | (tags == 9))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _ = M.doc_boundaries(ids[None], eos_id=ctok.eos_id)
            mp = model.hidden_multi_pass(ids, cu, pass_list=eval_passes, return_mid=True, return_coda_ctx=False)
            h = mp[prim_p]["h"].detach()
            h_mid = mp[prim_p]["h_mid"].detach()
            W = model.lm_head.weight.to(h.dtype)
            state = head.prepare(ids, h, h_mid, eos_id=ctok.eos_id)
            for _ in range(5):
                ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device, dtype=torch.long)
                lm = _base_lm_at_ix(mp, ix, W, eval_passes, eval_log_w, eval_temps)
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
    head, params, model, ctok, toks, cats, offs, doc_pool, T, device, rank, world,
    seed_salt: int, n_iters: int, lr: float, wd: float, tag: str, plan_tuple,
    lm_temp: float = 1.0, val_docs=None, eval_seed: int = 0,
):
    eval_passes, eval_log_w, eval_temps, prim_p = plan_tuple
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=(device.type == "cuda"))
    rng = np.random.default_rng((seed_salt, rank))
    inv_t = 1.0 / max(1e-3, float(lm_temp))
    eval_points = set()
    if val_docs is not None and n_iters >= 24:
        eval_points = {
            max(1, int(n_iters * 0.25)) - 1,
            max(1, int(n_iters * 0.50)) - 1,
            max(1, int(n_iters * 0.75)) - 1,
            n_iters - 1,
        }
    best_val = 1e9
    best_sd = None
    best_meta = None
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
        qi = np.flatnonzero((tags == 6) | (tags == 7) | (tags == 9))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _ = M.doc_boundaries(ids[None], eos_id=ctok.eos_id)
            mp = model.hidden_multi_pass(ids, cu, pass_list=eval_passes, return_mid=True, return_coda_ctx=False)
            h = mp[prim_p]["h"].detach()
            h_mid = mp[prim_p]["h_mid"].detach()
            W = model.lm_head.weight.to(h.dtype)

        for _ in range(3):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device, dtype=torch.long)
            lm = _base_lm_at_ix(mp, ix, W, eval_passes, eval_log_w, eval_temps)
            if abs(inv_t - 1.0) > 1e-4:
                lm = lm * inv_t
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
                f"[pointer_v3.1 {tag}] it={it}/{n_iters} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )
        if it in eval_points:
            v_bpb, v_base, v_tok, v_byt = _eval_holdout(
                head, model, ctok, toks, cats, offs, val_docs, T, device, world, eval_seed, plan_tuple
            )
            if v_bpb < best_val:
                best_val = v_bpb
                best_sd = copy.deepcopy(head.state_dict())
                best_meta = (v_bpb, v_base, v_tok, v_byt)
            head.train()

    if best_sd is not None:
        head.load_state_dict(best_sd)
        return best_meta
    return None


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out,
        n_iters: int = 140, fit_docs=None, eval_plan=None):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    tbls = tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, *tbls).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    init_state = copy.deepcopy(head.state_dict())
    plan_tuple = _parse_plan(model, eval_plan)

    hold_set = set(int(d) for d in holdout)
    oos_set = set(int(d) for d in fit_docs) - hold_set if (fit_docs is not None and len(fit_docs) >= 8) else set()
    stage1_docs = np.asarray(sorted(set(range(len(offs))) - hold_set - oos_set), dtype=np.int64)
    if len(stage1_docs) == 0:
        stage1_docs = np.asarray(sorted(set(range(len(offs))) - hold_set), dtype=np.int64)
    if len(stage1_docs) == 0:
        stage1_docs = np.arange(len(offs), dtype=np.int64)
    oos_docs = np.asarray(sorted(oos_set), dtype=np.int64)
    val_docs = list(holdout)[rank::world]

    best_bpb = 1e9
    best_stage = "none"
    best_state = None
    bpb_base = 0.0
    s_tok = 0
    s_byt = 0

    bpb_pure = None
    if len(oos_docs) >= 8:
        n_pure = max(12, int(n_iters * 0.75))
        res_pure = _train_stage(
            head, list(head.parameters()), model, ctok, toks, cats, offs, oos_docs, T, device, rank, world,
            seed_salt=(seed * 29 + 1117), n_iters=n_pure, lr=0.0020, wd=0.04, tag=f"A_pure_oos({len(oos_docs)})",
            plan_tuple=plan_tuple, lm_temp=1.0, val_docs=val_docs, eval_seed=seed,
        )
        if res_pure is not None:
            bpb_pure, bpb_base, s_tok, s_byt = res_pure
        else:
            bpb_pure, bpb_base, s_tok, s_byt = _eval_holdout(
                head, model, ctok, toks, cats, offs, val_docs, T, device, world, seed, plan_tuple
            )
        best_bpb = bpb_pure
        best_stage = "pure_oos"
        best_state = copy.deepcopy(head.state_dict())
        head.load_state_dict(init_state)

    n_s1 = max(10, int(n_iters * (0.65 if len(oos_docs) >= 8 else 1.0)))
    s1_temp = 1.75 if len(oos_docs) >= 8 else 1.0
    _train_stage(
        head, list(head.parameters()), model, ctok, toks, cats, offs, stage1_docs, T, device, rank, world,
        seed_salt=(seed * 31 + 4321), n_iters=n_s1, lr=0.0022, wd=0.015, tag=f"B1_train_T{s1_temp:.2f}({len(stage1_docs)})",
        plan_tuple=plan_tuple, lm_temp=s1_temp,
    )
    if len(oos_docs) >= 8:
        n_s2 = max(12, min(56, n_iters // 3))
        res_warm = _train_stage(
            head, list(head.parameters()), model, ctok, toks, cats, offs, oos_docs, T, device, rank, world,
            seed_salt=(seed * 37 + 8765), n_iters=n_s2, lr=0.0012, wd=0.03, tag=f"B2_warm_oos({len(oos_docs)})",
            plan_tuple=plan_tuple, lm_temp=1.0, val_docs=val_docs, eval_seed=seed,
        )
        if res_warm is not None:
            bpb_warm, bpb_b2, st2, sb2 = res_warm
        else:
            bpb_warm, bpb_b2, st2, sb2 = _eval_holdout(
                head, model, ctok, toks, cats, offs, val_docs, T, device, world, seed, plan_tuple
            )
        if bpb_warm < best_bpb:
            best_bpb = bpb_warm
            best_stage = "warm_oos"
            best_state = copy.deepcopy(head.state_dict())
        if rank == 0:
            print(
                f"[pointer_v3.1 wolpert] pure_oos={bpb_pure:.5f} warm_oos={bpb_warm:.5f} kept={best_stage} "
                f"(d={bpb_warm - bpb_pure:+.5f})",
                flush=True,
            )
    else:
        bpb_s1, bpb_base, s_tok, s_byt = _eval_holdout(
            head, model, ctok, toks, cats, offs, val_docs, T, device, world, seed, plan_tuple
        )
        if bpb_s1 < best_bpb:
            best_bpb = bpb_s1
            best_stage = "S1"
            best_state = copy.deepcopy(head.state_dict())

    if best_state is not None:
        head.load_state_dict(best_state)

    if rank == 0:
        print(
            f"[pointer_v3.1 holdout] stage={best_stage} base_bpb={bpb_base:.5f} ptr_bpb={best_bpb:.5f} "
            f"delta={best_bpb - bpb_base:+.5f} toks={s_tok} bytes={s_byt} wall={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval()
