"""8-GPU Distributed Fitting & Holdout Validation for Gutter-Rewind + Donor-Provenance SessionPointer."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def _extract_window(toks, cats, lo: int, hi: int, T: int, bos_id: int, bos_align: bool, device):
    raw_tok = np.asarray(toks[lo:hi], dtype=np.int64)
    raw_cat = np.asarray(cats[lo:hi], dtype=np.uint8)
    if len(raw_tok) == 0:
        return None, None
    if bos_align and bos_id is not None and int(raw_tok[0]) != int(bos_id):
        keep = min(len(raw_tok), max(1, T - 1))
        win_tok = np.empty(keep + 1, dtype=np.int64)
        win_tok[0] = int(bos_id)
        win_tok[1:] = raw_tok[:keep]
        win_cat = np.empty(keep + 1, dtype=np.uint8)
        win_cat[0] = 1
        win_cat[1:] = raw_cat[:keep]
    else:
        keep = min(len(raw_tok), T)
        win_tok = raw_tok[:keep]
        win_cat = raw_cat[:keep]
    if len(win_tok) < 2:
        return None, None
    ids = torch.from_numpy(win_tok).to(device=device, dtype=torch.long)
    return ids, win_cat[1:]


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
    use_ddp: bool = False,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    bos_align = bool(model.c.get("bos_align", False))
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    ptr_tables = tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, *ptr_tables).to(device)
    if use_ddp and world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.0022, weight_decay=0.005, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    en_t = ctok.token_to_id("<tool_call>")
    ex_t = ctok.token_to_id("</tool_call>")
    et_t = ctok.token_to_id("<|eot_id|>")
    en = -1 if en_t is None else int(en_t)
    ex = -1 if ex_t is None else int(ex_t)
    et = -1 if et_t is None else int(et_t)

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_list = sorted(set(int(x) for x in holdout if 0 <= int(x) < len(offs)))
    train_docs = np.asarray(
        [d for d in sorted(set(range(len(offs))) - set(holdout_list)) if int(offs[d, 1]) - int(offs[d, 0]) >= 4],
        dtype=np.int64,
    )
    if len(train_docs) == 0:
        train_docs = np.asarray([d for d in range(len(offs)) if int(offs[d, 1]) - int(offs[d, 0]) >= 2], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    n_train_iters = 4 if smoke_mode else 160
    lr_drop_it = max(2, int(n_train_iters * 0.72))

    # Build window-balanced validation slices across ranks so no single rank stalls on giant sessions.
    val_slices = []
    val_docs_src = holdout_list[: (4 if smoke_mode else len(holdout_list))]
    S_val = max(1, (T - 1) // 2)
    for d_i in val_docs_src:
        dlo, dhi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if dhi - dlo < 4:
            continue
        cur = dlo
        while cur < dhi:
            whi = min(dhi, cur + (T - 1 if bos_align and cur > dlo else T))
            if whi - cur >= 4:
                val_slices.append((cur, whi))
            if whi >= dhi:
                break
            cur += S_val
            if smoke_mode and len(val_slices) >= 24:
                break
    my_val = val_slices[rank::world] if world > 1 else val_slices

    # [full_nll, plain_nll, base_nll, tokens, bytes]
    stats = torch.zeros(5, dtype=torch.float64, device=device)
    W = model.lm_head.weight.detach().to(model.embed.weight.dtype)

    total_iters = n_train_iters + len(my_val)
    for it in range(total_iters):
        is_train = it < n_train_iters
        if is_train:
            doc = int(rng.choice(train_docs))
            dlo, dhi = int(offs[doc, 0]), int(offs[doc, 1])
            span = max(1, dhi - dlo - T + 1)
            lo = dlo + int(rng.integers(span))
            hi = min(dhi, lo + T)
        else:
            lo, hi = my_val[it - n_train_iters]

        ids, tgt_cats = _extract_window(toks, cats, lo, hi, T, bos_id, bos_align, device)
        if ids is None:
            dlo, dhi = int(offs[0, 0]), int(offs[0, 1])
            ids, tgt_cats = _extract_window(toks, cats, dlo, min(dhi, dlo + T), T, bos_id, bos_align, device)
        if ids is None:
            continue

        qi = np.flatnonzero((tgt_cats == 6) | (tgt_cats == 7))
        if len(qi) == 0:
            if not is_train:
                continue
            qi = np.arange(len(ids) - 1)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
            sink_l = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids,
                rope[0].index_select(0, pos),
                rope[1].index_select(0, pos),
                dk,
                cu,
                len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sink_l,
            ).detach()

        n_rnd = (1 if smoke_mode else 3) if is_train else (1 if smoke_mode else 4)
        q_batch = 64 if smoke_mode else 128
        for _ in range(n_rnd):
            ix_np = rng.choice(qi, size=min(q_batch, max(1, len(qi))) if not is_train else q_batch, replace=len(qi) < q_batch)
            ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
            lm = (h.index_select(0, ix) @ W.T).float()
            tgt = ids.index_select(0, ix + 1)
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, pos_ids=pos, enter_id=en, leave_id=ex, eot_id=et, use_rewind=True)
                nll, base = head(ids, h, ix, lm, state, tgt, use_provenance=True)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_ddp and world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                    grad.div_(float(world))
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                with torch.no_grad():
                    state_plain = head.prepare(ids, h, pos_ids=pos, enter_id=en, leave_id=ex, eot_id=et, use_rewind=False)
                    nll_plain, _ = head(ids, h, ix, lm, state_plain, tgt, use_provenance=False)
                    b_sum = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                    stats[0] += nll.double().sum()
                    stats[1] += nll_plain.double().sum()
                    stats[2] += base.double().sum()
                    stats[3] += float(nll.numel())
                    stats[4] += b_sum

        if is_train and (it % 40 == 0) and rank == 0:
            print(
                f"[pointer] iter={it}/{n_train_iters} nll={float(nll.detach().mean().item()):.4f} base={float(base.detach().mean().item()):.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp and world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    head.eval()
    ln2 = math.log(2.0)
    tot_bytes = max(1.0, float(stats[4].item()))
    tot_toks = int(round(float(stats[3].item())))
    base_bpb = float(stats[2].item()) / (tot_bytes * ln2)
    plain_bpb = float(stats[1].item()) / (tot_bytes * ln2)
    full_bpb = float(stats[0].item()) / (tot_bytes * ln2)
    gain_total = base_bpb - full_bpb
    gain_rewind_prov = plain_bpb - full_bpb
    enabled = (tot_toks == 0) or (full_bpb < base_bpb - 1e-5) or smoke_mode

    if rank == 0 and enabled:
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))

    info = {
        "enabled": bool(enabled),
        "val_tokens": tot_toks,
        "val_bytes": int(round(tot_bytes)),
        "sampled_base_bpb": round(base_bpb, 6),
        "sampled_ptr_plain_bpb": round(plain_bpb, 6),
        "sampled_ptr_rewind_prov_bpb": round(full_bpb, 6),
        "gain_vs_base_bpb": round(gain_total, 6),
        "gain_rewind_prov_vs_plain_bpb": round(gain_rewind_prov, 6),
        "controls_same_prev_bias": [
            round(float(head.controls[-1].bias[7].item()), 4),
            round(float(head.controls[-1].bias[8].item()), 4),
        ],
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[pointer_done] {info}", flush=True)
    return (head if enabled else None), info
