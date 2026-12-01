"""Pre-Cached 100% Out-of-Sample Unseen-Repo Multi-Trunk `SessionPointer` Fitter (`sr-23/exp03`).

Fits ALL `SessionPointer` parameters (`query, key, valkey, ctrl_in, ctrl_out, mix`) directly out-of-sample
on LPT-sharded unseen-repo `wolpert_docs` (with disjoint head+tail 32K windows on long sessions, falling
back to `seen_pool` only if `wolpert_docs` is empty), avoiding seen-trajectory LM memorization (`lm_gate -> 1`)
diagnosed across peer H100 ablations (`#fa557ca`, `#d7031a3`, `#4d468e5`).

Pre-computes trunk hidden states and ensemble log-probabilities ONCE per unseen/validation window (~18 windows/GPU),
reducing 8xH100 `fit_joint_pointer` wall time from ~70s to ~9s while enabling multi-checkpoint early stopping
and Stage-2 `head.mix` polish strictly guarded on disjoint unseen `val_docs`.
"""
import math
import os
import time
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

from pointer import SessionPointer, extract_special_ids, tables


def shard_docs_lpt(doc_ids: Sequence[int], offs: np.ndarray, rank: int, world: int, max_len: int = 32768):
    """Longest-processing-time-first greedy sharding across DDP ranks (`KNOWN_FAILURES.md` #2)."""
    items = sorted(
        [int(d) for d in doc_ids],
        key=lambda d: min(max_len, max(1, int(offs[d, 1]) - int(offs[d, 0]))),
        reverse=True,
    )
    loads = [0] * max(1, int(world))
    buckets = [[] for _ in range(max(1, int(world)))]
    for d in items:
        r = min(range(len(loads)), key=lambda idx: loads[idx])
        buckets[r].append(d)
        loads[r] += min(max_len, max(1, int(offs[d, 1]) - int(offs[d, 0])))
    return buckets[int(rank)]


def _allreduce_grads(params, world: int):
    if world <= 1 or not dist.is_initialized():
        return
    grads = [p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in params]
    flat = torch.cat(grads)
    dist.all_reduce(flat)
    flat.div_(float(world))
    for p, g in zip(params, flat.split([p.numel() for p in params])):
        if p.grad is None:
            p.grad = g.view_as(p).clone()
        else:
            p.grad.copy_(g.view_as(p))


def fit_joint_pointer(
    d_in: int,
    seq_len: int,
    doc_prep_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]],
    ctok,
    toks,
    cats,
    offs,
    canon_lut: np.ndarray,
    rank: int,
    world: int,
    seed: int,
    wolpert_docs: Sequence[int],
    val_docs: Sequence[int],
    out_dir: str,
    device: torch.device,
    n_stage1_iters: int = 240,
    wolpert_epochs: int = 2,
    q_per_round: int = 256,
    rounds_per_doc: int = 3,
    lr_peak: float = 1.8e-3,
    lr_min: float = 1.8e-4,
    wolpert_lr: float = 5.0e-4,
    weight_decay: float = 0.03,
) -> Tuple[SessionPointer, dict]:
    """Fit `SessionPointer` 100% OOS on pre-cached unseen-repo windows with unseen-val early stopping."""
    t0 = time.perf_counter()
    T = int(seq_len)
    eos_id = int(ctok.eos_id)
    sids = extract_special_ids(ctok, eos_id=eos_id)

    keys, emissions, g_mask, nl_ind = tables(ctok, canon_lut)
    head = SessionPointer(d_in, keys, emissions, is_gutter=g_mask, nl_indent=nl_ind, eos_id=eos_id).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    unseen_list = [int(d) for d in wolpert_docs]
    val_list = [int(d) for d in val_docs]
    excl = set(unseen_list) | set(val_list)
    seen_pool = np.asarray([i for i in range(len(offs)) if i not in excl], dtype=np.int64)
    if len(seen_pool) == 0:
        seen_pool = np.asarray([i for i in range(len(offs)) if i not in set(val_list)], dtype=np.int64)
    if len(seen_pool) == 0:
        seen_pool = np.arange(len(offs), dtype=np.int64)

    oos_stage1 = len(unseen_list) > 0
    if oos_stage1:
        train_doc_pool = unseen_list
    else:
        rng_fb = np.random.default_rng((seed, 9001))
        n_fb = min(len(seen_pool), max(16, 12 * max(1, world)))
        train_doc_pool = [int(x) for x in rng_fb.choice(seen_pool, size=n_fb, replace=False).tolist()]

    my_train_docs = shard_docs_lpt(train_doc_pool, offs, rank, world, max_len=T)
    if len(my_train_docs) == 0 and len(train_doc_pool) > 0:
        my_train_docs = [int(train_doc_pool[rank % len(train_doc_pool)])]
    my_val_docs = shard_docs_lpt(val_list, offs, rank, world, max_len=T)

    def _cache_slice(lo: int, hi: int):
        if hi - lo < 2:
            lo = int(offs[0, 0])
            hi = min(int(offs[0, 1]), lo + T)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        qi_np = np.flatnonzero((tags_np == 6) | (tags_np == 7))
        if len(qi_np) == 0:
            qi_np = np.arange(max(1, len(ids_np) - 1), dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        qi_gpu = torch.from_numpy(qi_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            h_joint, query_lp_fn = doc_prep_fn(ids)
            h_joint = h_joint.detach()
            lp_chunks, jsd_chunks = [], []
            for q_sub in qi_gpu.split(1024):
                lp_c, jsd_c = query_lp_fn(q_sub)
                lp_chunks.append(lp_c.detach().float())
                jsd_chunks.append(jsd_c.detach().float())
            lm_lp_all = torch.cat(lp_chunks, dim=0)
            ens_jsd_all = torch.cat(jsd_chunks, dim=0)
            keep_gpu = True
            if device.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(device)
                keep_gpu = bool(free_b > (18 << 30))
            if not keep_gpu:
                lm_lp_all = lm_lp_all.cpu()
                ens_jsd_all = ens_jsd_all.cpu()
        return (ids, qi_gpu, h_joint, lm_lp_all, ens_jsd_all)

    val_cache: List[tuple] = []
    for doc in my_val_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo = hi - T
        val_cache.append(_cache_slice(lo, hi))

    train_cache: List[tuple] = []
    allow_head_win = bool(oos_stage1 and T >= 4096)
    for doc in my_train_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        span = hi - lo
        lo_tail = (hi - T) if span > T else lo
        train_cache.append(_cache_slice(lo_tail, hi))
        if allow_head_win and span >= (T + T // 4) and len(train_cache) < 22:
            train_cache.append(_cache_slice(lo, lo + T))

    t_cache_s = time.perf_counter() - t0
    rng = np.random.default_rng((seed, 4321, rank))

    def _slice_cached_q(lm_lp_all: torch.Tensor, ens_jsd_all: torch.Tensor, q_loc: torch.Tensor):
        if lm_lp_all.device.type == "cpu":
            q_cpu = q_loc.detach().cpu()
            return (
                lm_lp_all.index_select(0, q_cpu).to(device=device, dtype=torch.float32),
                ens_jsd_all.index_select(0, q_cpu).to(device=device, dtype=torch.float32),
            )
        return lm_lp_all.index_select(0, q_loc), ens_jsd_all.index_select(0, q_loc)

    def _eval_holdout() -> Tuple[float, float, int, int]:
        head.eval()
        st = torch.zeros(4, dtype=torch.float64, device=device)
        with torch.no_grad():
            for (ids, qi_gpu, h_joint, lm_lp_all, ens_jsd_all) in val_cache:
                state = head.prepare(ids, h_joint, sids)
                n_q = int(qi_gpu.numel())
                for a in range(0, n_q, 256):
                    b = min(n_q, a + 256)
                    q_loc = torch.arange(a, b, device=device, dtype=torch.long)
                    ix = qi_gpu[a:b]
                    lm_lp, ens_jsd = _slice_cached_q(lm_lp_all, ens_jsd_all, q_loc)
                    tgt = ids[ix + 1]
                    nll, base = head(ids, h_joint, ix, lm_lp, state, target=tgt, ens_jsd=ens_jsd)
                    b_sum = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                    st[0] += nll.double().sum()
                    st[1] += base.double().sum()
                    st[2] += float(nll.numel())
                    st[3] += b_sum
        if world > 1 and dist.is_initialized():
            dist.all_reduce(st)
        nll_s, base_s, ntok_s, nbyt_s = [float(x) for x in st.tolist()]
        bpb_ptr = (nll_s / math.log(2.0)) / max(1.0, nbyt_s)
        bpb_base = (base_s / math.log(2.0)) / max(1.0, nbyt_s)
        return bpb_base, bpb_ptr, int(ntok_s), int(nbyt_s)

    # Stage 1: Full OOS representation + gate training on pre-cached unseen-repo windows with unseen-val early stopping
    n_s1 = max(1, int(n_stage1_iters))
    ckpt_set = {max(0, int(round(f * n_s1)) - 1) for f in (0.20, 0.40, 0.60, 0.80, 1.0)}
    all_params = list(head.parameters())
    opt1 = torch.optim.AdamW(all_params, lr=lr_peak, weight_decay=float(weight_decay), fused=(device.type == "cuda"))

    best_s1_bpb = float("inf")
    best_s1_it = 0
    best_s1_sd = None
    bpb_base = 0.0
    ntok_s, nbyt_s = 0, 0

    head.train()
    for it in range(n_s1):
        slot = int(rng.integers(len(train_cache)))
        ids, qi_gpu, h_joint, lm_lp_all, ens_jsd_all = train_cache[slot]
        n_q = int(qi_gpu.numel())
        frac = float(it) / float(max(1, n_s1 - 1))
        lr_cur = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * frac))
        opt1.param_groups[0]["lr"] = lr_cur

        for _ in range(int(rounds_per_doc)):
            q_sz = min(int(q_per_round), max(1, n_q))
            q_np = rng.choice(n_q, size=q_sz, replace=(n_q < q_sz))
            q_loc = torch.from_numpy(np.asarray(q_np, dtype=np.int64)).to(device=device, dtype=torch.long)
            ix = qi_gpu.index_select(0, q_loc)
            with torch.no_grad():
                lm_lp, ens_jsd = _slice_cached_q(lm_lp_all, ens_jsd_all, q_loc)
            tgt = ids[ix + 1]
            state = head.prepare(ids, h_joint, sids)
            nll, base = head(ids, h_joint, ix, lm_lp, state, target=tgt, ens_jsd=ens_jsd)
            opt1.zero_grad(set_to_none=True)
            nll.mean().backward()
            _allreduce_grads(all_params, world)
            torch.nn.utils.clip_grad_norm_(all_params, 2.0)
            opt1.step()

        if it in ckpt_set:
            bpb_base, bpb_ck, ntok_s, nbyt_s = _eval_holdout()
            better = (bpb_ck <= best_s1_bpb) if nbyt_s > 0 else True
            if world > 1 and dist.is_initialized():
                fl = torch.tensor([1 if better else 0], dtype=torch.int32, device=device)
                dist.broadcast(fl, src=0)
                better = bool(int(fl.item()) == 1)
            if better:
                best_s1_bpb = bpb_ck
                best_s1_it = it + 1
                best_s1_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
            head.train()

        if (it % 60 == 0 or it == n_s1 - 1) and rank == 0:
            print(
                f"[pointer s1-oos] it={it + 1}/{n_s1} lr={lr_cur:.5f} "
                f"nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f} "
                f"best_val={best_s1_bpb:.5f}@{best_s1_it} t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    if best_s1_sd is not None:
        head.load_state_dict(best_s1_sd)
        bpb_s1 = best_s1_bpb
    else:
        bpb_base, bpb_s1, ntok_s, nbyt_s = _eval_holdout()
        best_s1_it = n_s1

    bpb_final = bpb_s1
    bpb_s2 = bpb_s1
    wolpert_used = False

    # Stage 2: Low-LR `head.mix` calibration polish on unseen-repo `train_cache`
    if oos_stage1 and int(wolpert_epochs) > 0 and len(train_cache) > 0:
        mix_backup = {k: v.detach().clone() for k, v in head.mix.state_dict().items()}
        for p in head.parameters():
            p.requires_grad_(False)
        mix_params = list(head.mix.parameters())
        for p in mix_params:
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(mix_params, lr=wolpert_lr, weight_decay=5e-3, fused=(device.type == "cuda"))
        n_slots = len(train_cache)
        if world > 1 and dist.is_initialized():
            ns_t = torch.tensor([n_slots], dtype=torch.int32, device=device)
            dist.all_reduce(ns_t, op=dist.ReduceOp.MAX)
            n_slots = max(1, int(ns_t.item()))
        tot_w = int(wolpert_epochs) * n_slots
        w_rng = np.random.default_rng((seed, 7777, rank))
        w_it = 0
        head.train()
        for ep in range(int(wolpert_epochs)):
            perm = w_rng.permutation(len(train_cache))
            for s_i in range(n_slots):
                ids, qi_gpu, h_joint, lm_lp_all, ens_jsd_all = train_cache[int(perm[s_i % len(train_cache)])]
                n_q = int(qi_gpu.numel())
                frac = float(w_it) / float(max(1, tot_w - 1))
                opt2.param_groups[0]["lr"] = (0.1 * wolpert_lr) + 0.5 * (0.9 * wolpert_lr) * (1.0 + math.cos(math.pi * frac))
                with torch.no_grad():
                    state = head.prepare(ids, h_joint, sids)
                for _ in range(int(rounds_per_doc)):
                    q_sz = min(int(q_per_round), max(1, n_q))
                    q_np = w_rng.choice(n_q, size=q_sz, replace=(n_q < q_sz))
                    q_loc = torch.from_numpy(np.asarray(q_np, dtype=np.int64)).to(device=device, dtype=torch.long)
                    ix = qi_gpu.index_select(0, q_loc)
                    with torch.no_grad():
                        lm_lp, ens_jsd = _slice_cached_q(lm_lp_all, ens_jsd_all, q_loc)
                    tgt = ids[ix + 1]
                    nll, _ = head(ids, h_joint, ix, lm_lp, state, target=tgt, ens_jsd=ens_jsd)
                    opt2.zero_grad(set_to_none=True)
                    nll.mean().backward()
                    _allreduce_grads(mix_params, world)
                    torch.nn.utils.clip_grad_norm_(mix_params, 2.0)
                    opt2.step()
                w_it += 1
        for p in head.parameters():
            p.requires_grad_(True)

        _, bpb_s2, _, _ = _eval_holdout()
        use_s2 = (bpb_s2 <= bpb_s1) if nbyt_s > 0 else True
        if world > 1 and dist.is_initialized():
            fl = torch.tensor([1 if use_s2 else 0], dtype=torch.int32, device=device)
            dist.broadcast(fl, src=0)
            use_s2 = bool(int(fl.item()) == 1)
        if use_s2:
            wolpert_used = True
            bpb_final = bpb_s2
        else:
            head.mix.load_state_dict(mix_backup)
            bpb_final = bpb_s1

    n_train_wins_loc = len(train_cache)
    del train_cache, val_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    head.eval()
    enabled = bool((bpb_base - bpb_final) >= 0.00010) if nbyt_s > 0 else True
    if world > 1 and dist.is_initialized():
        fl = torch.tensor([1 if enabled else 0], dtype=torch.int32, device=device)
        dist.broadcast(fl, src=0)
        enabled = bool(int(fl.item()) == 1)

    info = {
        "fit_s": round(time.perf_counter() - t0, 2),
        "cache_s": round(t_cache_s, 2),
        "d_in": int(d_in),
        "oos_stage1": bool(oos_stage1),
        "rank0_train_windows": int(n_train_wins_loc),
        "best_s1_iter": int(best_s1_it),
        "val_tokens": int(ntok_s),
        "val_bytes": int(nbyt_s),
        "base_bpb": round(bpb_base, 6),
        "s1_bpb": round(bpb_s1, 6),
        "s2_bpb": round(bpb_s2, 6),
        "ptr_bpb": round(bpb_final, 6),
        "delta_bpb": round(bpb_final - bpb_base, 6),
        "wolpert_n_docs": int(len(unseen_list)),
        "wolpert_used": bool(wolpert_used),
        "enabled": bool(enabled),
    }
    if rank == 0:
        if enabled:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        print(
            f"[pointer done] fit={info['fit_s']:.1f}s(cache={t_cache_s:.1f}s) d_in={d_in} oos={oos_stage1} "
            f"val_bytes={nbyt_s}: base={bpb_base:.5f} -> s1={bpb_s1:.5f}@{best_s1_it} -> s2={bpb_s2:.5f} "
            f"(final={bpb_final:.5f}, delta={bpb_final - bpb_base:+.5f} BPB, wolpert_used={wolpert_used}, enabled={enabled})",
            flush=True,
        )
    return (head if enabled else None), info


def fit(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank,
    world,
    seed,
    ptr_fit_docs,
    val_docs,
    out,
    n_iters: int = 240,
    use_dual_depth: bool = True,
):
    """Single-model compatibility wrapper around `fit_joint_pointer`."""
    import model as M
    from pointer import concat_norm_hidden

    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    et = ctok.token_to_id("<|eot_id|>")
    et = -1 if et is None else int(et)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)

    def _prep_single(ids: torch.Tensor):
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
        sl = (~dk) | (ids == et) if et >= 0 else (~dk)
        if use_dual_depth:
            h, h_mid = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=sl,
                return_mid_hidden=True,
            )
            h = h.detach()
            h_norm = concat_norm_hidden([h, h_mid.detach()], out_dtype=h.dtype)
        else:
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=sl,
            ).detach()
            h_norm = concat_norm_hidden([h], out_dtype=h.dtype)
        W = model.lm_head.weight.detach().to(h.dtype)

        def _q_fn(ix: torch.Tensor):
            lg = (h[ix] @ W.T).float()
            jsd = torch.zeros((len(ix), 1), dtype=torch.float32, device=device)
            return lg, jsd

        return h_norm, _q_fn

    d_ptr = (2 if use_dual_depth else 1) * int(model.c["hidden"])
    return fit_joint_pointer(
        d_in=d_ptr,
        seq_len=T,
        doc_prep_fn=_prep_single,
        ctok=ctok,
        toks=toks,
        cats=cats,
        offs=offs,
        canon_lut=tagger.canon_lut,
        rank=rank,
        world=world,
        seed=seed,
        wolpert_docs=ptr_fit_docs,
        val_docs=val_docs,
        out_dir=out,
        device=device,
        n_stage1_iters=n_iters,
    )
