"""8-GPU parallel fitting & unseen-repo holdout validation for FiveViewSessionPointer."""

import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import FiveViewSessionPointer, build_pointer_tables, call_positions


def _extract_bos_aligned_slice(
    toks: np.ndarray,
    cats: np.ndarray,
    lo: int,
    hi: int,
    bos_id: int | None,
    bos_align: bool,
):
    L = int(hi - lo)
    if L < 2:
        return None, None
    if bos_align and bos_id is not None and int(toks[lo]) != int(bos_id):
        ids_np = np.empty(L, dtype=np.int64)
        ids_np[0] = int(bos_id)
        ids_np[1:] = toks[lo : hi - 1]
        # Target at query index q predicts ids_np[q + 1]:
        # q == 0 predicts toks[lo] -> cats[lo]; q >= 1 predicts toks[lo + q] -> cats[lo + q].
        tags_np = np.asarray(cats[lo : hi - 1], dtype=np.uint8)
    else:
        ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
        tags_np = np.asarray(cats[lo + 1 : hi], dtype=np.uint8)
    return ids_np, tags_np


def fit_five_view_pointer(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    rank: int,
    world: int,
    seed: int,
    holdout_docs: set[int],
    out_dir: str,
    n_train_iters: int = 128,
    min_gain_bpb: float = 0.00010,
    force_enable: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    bos_align = bool(model.c.get("bos_align", False))
    eff_bos = int(ctok.bos_id) if (bos_align and ctok.bos_id is not None) else None
    bos_arg = int(eff_bos) if eff_bos is not None else -1
    eos_id = int(ctok.eos_id)

    keys_lut, emissions = build_pointer_tables(ctok, V)
    head = FiveViewSessionPointer(dim, keys_lut, emissions).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.0022, weight_decay=0.005, fused=(device.type == "cuda")
    )
    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    tc_en = ctok.token_to_id("<tool_call>")
    tc_ex = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")
    enter_id = int(tc_en) if tc_en is not None else -1
    leave_id = int(tc_ex) if tc_ex is not None else -1
    eot_id = int(et_id) if et_id is not None else -1

    n_docs = int(len(offs))
    holdout_sorted = sorted(int(d) for d in holdout_docs if 0 <= int(d) < n_docs)
    train_pool = np.asarray(
        sorted(set(range(n_docs)) - set(holdout_sorted)), dtype=np.int64
    )
    if len(train_pool) == 0:
        train_pool = np.arange(max(1, n_docs), dtype=np.int64)
    if len(holdout_sorted) == 0:
        holdout_sorted = [int(train_pool[-1])]

    val_docs = holdout_sorted[rank::world]
    rng = np.random.default_rng((int(seed), 43210, int(rank)))
    lr_drop_it = max(1, int(round(0.75 * n_train_iters)))
    stats = torch.zeros(4, dtype=torch.float64, device=device)

    total_iters = int(n_train_iters) + len(val_docs)
    for it in range(total_iters):
        is_train = it < int(n_train_iters)
        if is_train:
            doc = int(rng.choice(train_pool)) if len(offs) > 0 else -1
        else:
            doc = int(val_docs[it - int(n_train_iters)])

        if doc < 0 or doc >= len(offs):
            continue
        d_lo, d_hi = int(offs[doc, 0]), int(offs[doc, 1])
        d_len = d_hi - d_lo
        if d_len < 4:
            d_lo, d_hi = int(offs[0, 0]), int(offs[0, 1])
            d_len = d_hi - d_lo
        if d_len < 4:
            continue

        if is_train:
            span = max(1, d_len - T + 1)
            lo = d_lo + int(rng.integers(span))
            hi = min(d_hi, lo + T)
        else:
            # Score deterministic tail/mid window up to T tokens on unseen-repo holdout session
            hi = d_hi
            lo = max(d_lo, hi - T)

        ids_np, tags_np = _extract_bos_aligned_slice(toks, cats, lo, hi, ctok.bos_id, bos_align)
        if ids_np is None or len(ids_np) < 4:
            continue

        ids = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id, bos_id=eff_bos)
            lp = torch.log1p(pos.float() * (1.0 / 16.0))
            sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0].index_select(0, pos), rope[1].index_select(0, pos),
                dk, cu, len(ids), log_pos=lp, sink_local=sl,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        call_ix_gpu = call_positions(ids, enter_id, leave_id, eot_id, eos=eos_id, bos=bos_arg)
        call_ix_np = call_ix_gpu.cpu().numpy()
        call_ix_np = call_ix_np[call_ix_np < (len(ids_np) - 1)]
        arg_mask = (tags_np == 6) | (tags_np == 7)
        if len(call_ix_np) > 0:
            arg_call_np = call_ix_np[arg_mask[call_ix_np]]
            qi = arg_call_np if len(arg_call_np) > 0 else call_ix_np
        else:
            qi = np.flatnonzero(arg_mask)
        if len(qi) == 0:
            if not is_train:
                continue
            qi = np.arange(len(ids_np) - 1, dtype=np.int64)

        if is_train:
            head.train()
            n_rounds = 3
            for _ in range(n_rounds):
                ix_np = rng.choice(qi, size=128, replace=(len(qi) < 128))
                ix = torch.from_numpy(ix_np.astype(np.int64)).to(device)
                lm = (h.index_select(0, ix) @ W.t()).float()
                tgt = ids.index_select(0, ix + 1)
                with torch.enable_grad():
                    state = head.prepare(ids, h, eos_id=eos_id, bos_id=bos_arg)
                    nll, base = head(ids, h, ix, lm, state, target=tgt)
                    loss = nll.mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                if world > 1 and dist.is_initialized():
                    grads = [p.grad.flatten() for p in head.parameters() if p.grad is not None]
                    if grads:
                        flat_g = torch.cat(grads)
                        dist.all_reduce(flat_g)
                        flat_g.div_(float(world))
                        off_g = 0
                        for p in head.parameters():
                            if p.grad is not None:
                                n_p = p.grad.numel()
                                p.grad.copy_(flat_g[off_g : off_g + n_p].view_as(p.grad))
                                off_g += n_p
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
        else:
            head.eval()
            with torch.no_grad():
                state = head.prepare(ids, h, eos_id=eos_id, bos_id=bos_arg)
                all_q = torch.from_numpy(qi.astype(np.int64)).to(device)
                for q_chunk in all_q.split(128):
                    nq = int(q_chunk.numel())
                    if nq == 0:
                        continue
                    q_pad = torch.nn.functional.pad(q_chunk, (0, 128 - nq))
                    lm = (h.index_select(0, q_pad) @ W.t()).float()
                    tgt_pad = ids.index_select(0, (q_pad + 1).clamp_max(len(ids) - 1))
                    nll, base = head(ids, h, q_pad, lm, state, target=tgt_pad)
                    nll_v = nll[:nq].double()
                    base_v = base[:nq].double()
                    tgt_cpu = tgt_pad[:nq].cpu().numpy()
                    nb = float(ctok.pb_lens[tgt_cpu].sum())
                    stats[0] += nll_v.sum()
                    stats[1] += base_v.sum()
                    stats[2] += float(nq)
                    stats[3] += nb

        if is_train and (it % 32 == 0 or it == n_train_iters - 1) and rank == 0 and n_train_iters >= 8:
            print(
                f"[pointer] iter={it+1}/{n_train_iters} nll={float(nll.mean()):.4f} "
                f"base={float(base.mean()):.4f} dt={time.perf_counter()-t0:.2f}s",
                flush=True,
            )

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)

    nll_sum, base_sum, n_tok, n_bytes = [float(x) for x in stats.tolist()]
    ln2_bytes = max(1.0, n_bytes * math.log(2.0))
    trunk_bpb = base_sum / ln2_bytes
    pointer_bpb = nll_sum / ln2_bytes
    gain_bpb = trunk_bpb - pointer_bpb
    enabled = bool(force_enable or (n_bytes >= 64.0 and gain_bpb >= float(min_gain_bpb)))

    head.eval()
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        if enabled:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        print(
            f"[pointer holdout] trunk_bpb={trunk_bpb:.6f} pointer_bpb={pointer_bpb:.6f} "
            f"gain={gain_bpb:+.6f} tokens={int(n_tok)} bytes={int(n_bytes)} "
            f"enabled={enabled} dt={time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    info = {
        "enabled": enabled,
        "trunk_bpb": round(trunk_bpb, 6),
        "pointer_bpb": round(pointer_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "tokens": int(n_tok),
        "bytes": int(n_bytes),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    return (head if enabled else None), info
