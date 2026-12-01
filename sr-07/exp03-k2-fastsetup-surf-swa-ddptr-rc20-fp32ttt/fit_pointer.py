"""DDP-parallel 2-stage fitting of Dual-Depth 5-view SessionPointerV3 on frozen `(h_final, h_mid)` trunk states:
  Stage 1: Full pointer training on `train_docs` (cosine LR 2.5e-3 -> 2.5e-4, Dropout=0.10).
  Stage 2 (Wolpert OOS Stacking): Freeze Q/K/controls and recalibrate ONLY `head.mix`
           on unseen-repo holdout docs `holdout[16:40]` with strict monotonic guard on disjoint
           `holdout[40:]`, fixing multi-epoch in-sample trunk overconfidence while keeping
           `holdout[:16]` 100% untouched for TTT & ensemble calibration.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_train_iters: int = 144):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut), key_dim=96, dropout=0.10).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    base_lr = 2.5e-3
    min_lr = 2.5e-4
    optim = torch.optim.AdamW(head.parameters(), lr=base_lr, weight_decay=0.008, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    et_id = -1 if et is None else int(et)
    eos_id = int(ctok.eos_id)
    rng = np.random.default_rng((seed, 4321, rank))
    hold_list = list(holdout)
    val = hold_list[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(hold_list)))
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    q_per_round = 192 if device.type == "cuda" else 64

    for it in range(n_train_iters + len(val)):
        is_train = it < n_train_iters
        head.train(is_train)
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            doc = val[it - n_train_iters]
        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sl = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
            h_raw, h_mid_raw = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sl,
                return_mid=True,
            )
            h = h_raw.detach()
            h_mid = h_mid_raw.detach() if h_mid_raw is not None else None
            W = model.lm_head.weight.float()
        if is_train:
            prog = float(it) / float(max(1, n_train_iters - 1))
            optim.param_groups[0]["lr"] = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for _ in range(4 if is_train else 5):
            ix = torch.tensor(rng.choice(qi, size=q_per_round, replace=len(qi) < q_per_round), device=device)
            with M._ieee_fp32_matmul():
                lm = F.linear(h[ix].float(), W)
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, eos_id=eos_id, h_mid=h_mid)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                stats += torch.stack((
                    nll.detach().double().sum(),
                    base.detach().double().sum(),
                    torch.as_tensor(float(nll.numel()), dtype=torch.float64, device=device),
                    torch.as_tensor(float(ctok.pb_lens[tgt.cpu().numpy()].sum()), dtype=torch.float64, device=device),
                ))
        if is_train and (it % 40 == 0 or it == n_train_iters - 1) and rank == 0:
            print(
                f"[pointer_v3] it={it}/{n_train_iters} nll={float(nll.detach().mean()):.4f} "
                f"base={float(base.detach().mean()):.4f} lr={optim.param_groups[0]['lr']:.5f}",
                flush=True,
            )

    head.eval()
    if world > 1:
        dist.all_reduce(stats)
    s_list = stats.tolist()
    ln2 = float(np.log(2.0))
    ptr_bpb = (s_list[0] / ln2 / max(1.0, s_list[3])) if s_list[3] > 0 else 0.0
    base_bpb = (s_list[1] / ln2 / max(1.0, s_list[3])) if s_list[3] > 0 else 0.0

    # Stage 2 (Wolpert OOS Mix-Gate Calibration):
    # Keep `hold_list[:16]` untouched for TTT/ensemble cal; fit `head.mix` on
    # `hold_list[16:40]` and strictly guard on disjoint `hold_list[40:]`.
    s2_info = {"ran": False}
    if len(hold_list) >= 8:
        if len(hold_list) >= 48:
            oos_cal_docs = hold_list[16:40]
            oos_val_docs = hold_list[40:]
        else:
            mid = len(hold_list) // 2
            oos_cal_docs = hold_list[:mid]
            oos_val_docs = hold_list[mid:]

        def _extract_doc_cache(doc_idx, n_batches, rng_loc):
            lo_d, hi_d = map(int, offs[doc_idx])
            if hi_d - lo_d > T:
                lo_d += int(rng_loc.integers(max(1, hi_d - lo_d - T + 1)))
                hi_d = min(hi_d, lo_d + T)
            if hi_d - lo_d < 2:
                lo_d, hi_d = map(int, offs[0])
                hi_d = min(hi_d, lo_d + T)
            ids_d = torch.from_numpy(np.array(toks[lo_d:hi_d], dtype=np.int64)).to(device)
            tags_d = np.array(cats[lo_d + 1:hi_d])
            qi_d = np.flatnonzero((tags_d == 6) | (tags_d == 7))
            if not len(qi_d):
                qi_d = np.arange(len(ids_d) - 1)
            head.eval()
            with torch.no_grad():
                cu_d, _, pos_d, dk_d = M.doc_boundaries_and_pos(ids_d[None], eos_id)
                sl_d = (~dk_d) | (ids_d == et_id) if et_id >= 0 else (~dk_d)
                h_d_raw, hm_d_raw = model.hidden(
                    ids_d, rope[0][pos_d], rope[1][pos_d], dk_d, cu_d, len(ids_d),
                    log_pos=torch.log1p(pos_d.float() / 16.0), sink_local=sl_d,
                    return_mid=True,
                )
                h_d = h_d_raw.detach()
                hm_d = hm_d_raw.detach() if hm_d_raw is not None else None
                W_d = model.lm_head.weight.float()
                state_d = head.prepare(ids_d, h_d, eos_id=eos_id, h_mid=hm_d)
                batches = []
                for _ in range(n_batches):
                    ix_d = torch.tensor(rng_loc.choice(qi_d, size=q_per_round, replace=len(qi_d) < q_per_round), device=device)
                    with M._ieee_fp32_matmul():
                        lm_d = F.linear(h_d[ix_d].float(), W_d)
                    tgt_d = ids_d[ix_d + 1]
                    b_cnt = float(ctok.pb_lens[tgt_d.cpu().numpy()].sum())
                    batches.append((ix_d, lm_d, tgt_d, b_cnt))
            return ids_d, h_d, state_d, batches

        def _eval_oos_val(val_cache):
            st_v = torch.zeros(2, dtype=torch.float64, device=device)
            head.eval()
            with torch.no_grad():
                for ids_d, h_d, state_d, batches in val_cache:
                    for ix_d, lm_d, tgt_d, b_cnt in batches:
                        nll_d, _ = head(ids_d, h_d, ix_d, lm_d, state_d, tgt_d)
                        st_v[0] += float(nll_d.detach().double().sum().item())
                        st_v[1] += b_cnt
            if world > 1:
                dist.all_reduce(st_v)
            return float(st_v[0].item() / max(1.0, st_v[1].item())) / ln2

        rng_s2 = np.random.default_rng((seed, 9876, rank))
        val_cache = [_extract_doc_cache(d, 5, rng_s2) for d in oos_val_docs[rank::world]]
        pre_val_bpb = _eval_oos_val(val_cache)

        n_cal_steps = max(1, (len(oos_cal_docs) + world - 1) // world)
        cal_docs_rank = [oos_cal_docs[(rank + s * world) % len(oos_cal_docs)] for s in range(n_cal_steps)]
        cal_cache = [_extract_doc_cache(d, 4, rng_s2) for d in cal_docs_rank]

        pre_mix_state = {k: v.detach().clone() for k, v in head.mix.state_dict().items()}
        for p in head.parameters():
            p.requires_grad_(False)
        for p in head.mix.parameters():
            p.requires_grad_(True)
        mix_params = list(head.mix.parameters())
        opt_mix = torch.optim.AdamW(mix_params, lr=1.2e-3, weight_decay=0.02, fused=(device.type == "cuda"))

        n_epochs_s2 = 5
        tot_s2 = max(1, n_epochs_s2 * len(cal_cache) * 4)
        step_s2 = 0
        for _ in range(n_epochs_s2):
            head.train()
            for ids_d, h_d, state_d, batches in cal_cache:
                for ix_d, lm_d, tgt_d, _ in batches:
                    prog_s2 = float(step_s2) / float(max(1, tot_s2 - 1))
                    opt_mix.param_groups[0]["lr"] = 2e-4 + 0.5 * (1.2e-3 - 2e-4) * (1.0 + math.cos(math.pi * prog_s2))
                    step_s2 += 1
                    nll_d, _ = head(ids_d, h_d, ix_d, lm_d, state_d, tgt_d)
                    opt_mix.zero_grad(set_to_none=True)
                    nll_d.mean().backward()
                    if world > 1:
                        grad_m = torch.cat([p.grad.flatten() for p in mix_params])
                        dist.all_reduce(grad_m)
                        grad_m.div_(world)
                        for p, g in zip(mix_params, grad_m.split([p.numel() for p in mix_params])):
                            p.grad.copy_(g.view_as(p))
                    torch.nn.utils.clip_grad_norm_(mix_params, 1.0)
                    opt_mix.step()

        post_val_bpb = _eval_oos_val(val_cache)
        accepted = post_val_bpb < pre_val_bpb - 5e-5
        if not accepted:
            head.mix.load_state_dict(pre_mix_state)
        for p in head.parameters():
            p.requires_grad_(True)
        s2_info = {
            "ran": True,
            "accepted": bool(accepted),
            "pre_oos_val_bpb": round(pre_val_bpb, 6),
            "post_oos_val_bpb": round(post_val_bpb, 6),
            "gain_bpb": round(pre_val_bpb - post_val_bpb, 6),
            "cal_docs": len(oos_cal_docs),
            "val_docs": len(oos_val_docs),
        }
        if rank == 0:
            tag_s2 = "ACCEPTED" if accepted else "REVERTED"
            print(
                f"[pointer_v3 stage2_wolpert] {tag_s2} pre_oos_val={pre_val_bpb:.5f} "
                f"post_oos_val={post_val_bpb:.5f} gain={pre_val_bpb - post_val_bpb:+.5f} "
                f"(cal_docs={len(oos_cal_docs)} val_docs={len(oos_val_docs)})",
                flush=True,
            )
        del val_cache, cal_cache

    fit_s = round(time.perf_counter() - t0, 2)
    info = {
        "version": 3,
        "dual_depth": True,
        "n_views": int(head.N_VIEWS),
        "key_dim": int(head.key_dim),
        "fit_s": fit_s,
        "sampled_ptr_bpb": round(ptr_bpb, 6),
        "sampled_base_bpb": round(base_bpb, 6),
        "sampled_gain_bpb": round(base_bpb - ptr_bpb, 6),
        "sampled_tokens": int(round(s_list[2])),
        "sampled_bytes": int(round(s_list[3])),
        "stage2_wolpert": s2_info,
    }
    if rank == 0:
        print(
            f"[pointer_v3 train-holdout sampled] ptr_bpb={ptr_bpb:.5f} base_bpb={base_bpb:.5f} "
            f"gain={base_bpb - ptr_bpb:+.5f} toks={info['sampled_tokens']} fit_s={fit_s}s",
            flush=True,
        )
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval(), info
