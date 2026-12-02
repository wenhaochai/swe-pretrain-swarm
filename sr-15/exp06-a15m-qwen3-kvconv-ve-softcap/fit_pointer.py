"""Fast Window-Sharded Unseen-Repo Evaluator (`eval_trunk_bpb`) + Pointer Fitter (`fit_pointer.py`).

Upgrades `eval_trunk_bpb` over `sr-30`:
  1. Shards across `(doc, slo, lo, hi, prev_hi)` windows sorted longest-first (`windows[rank::world]`,
     eliminating straggler document imbalance — `KNOWN_FAILURES.md #2`).
  2. Supports both `Qwen3KVsconvVESoftcap` (`arch == "qwen3_kvsconv_ve_softcap"`, including asymmetric
     sigmoid logit softcap `23 * sigmoid((z + 5) / 7.5)`) and `MHGAU`.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import MultiScaleSessionPointer, call_positions, tables


def _apply_softcap_if_enabled(logits: torch.Tensor, model) -> torch.Tensor:
    if getattr(model, "logit_softcap", False):
        return 23.0 * torch.sigmoid((logits.float() + 5.0) * (1.0 / 7.5))
    return logits


def _forward_hidden(model, ids, rope, pos, dk, cu, eot_id, return_mid: bool = False):
    if model.c.get("arch") == "qwen3_kvsconv_ve_softcap":
        return model.hidden(
            ids, rope[0][pos], rope[1][pos], cu, max(1, len(ids)),
            doc_keep=dk, return_mid=return_mid,
        )
    sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
    return model.hidden(
        ids, rope[0][pos], rope[1][pos], dk, cu, max(1, len(ids)),
        log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
        sink_local=sl,
        return_mid=return_mid,
    )


@torch.no_grad()
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    """Exact window-sharded distributed unseen-repo `tool_args` BPB (`cats in {6, 7}`) in ~0.25s on 8xH100."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] if model.c.get("arch") == "qwen3_kvsconv_ve_softcap" else model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = model.lm_head.weight

    # Enumerate all scorable windows across `val_docs` and sort longest-first (`KNOWN_FAILURES.md #2`)
    all_windows = []
    for doc in val_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            if np.any((cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)):
                all_windows.append((hi - lo, slo, lo, hi, prev_hi))
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    all_windows.sort(key=lambda w: -w[0])
    my_windows = all_windows[rank::world]

    tot_nll = 0.0
    tot_bytes = 0
    for _, slo, lo, hi, prev_hi in my_windows:
        ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
        cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
        score_from = max(1, prev_hi - lo)
        arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
        if not np.any(arg_mask):
            continue
        q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
        ids = torch.from_numpy(ids_np).to(device)
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
        h = _forward_hidden(model, ids, rope, pos, dk, cu, eot_id, return_mid=False)
        q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
        tgt = ids.index_select(0, q_ix + 1)
        W_dt = W.to(h.dtype)
        for c0 in range(0, len(q_ix), 512):
            qc = q_ix[c0 : c0 + 512]
            tc = tgt[c0 : c0 + 512]
            logits = _apply_softcap_if_enabled((h.index_select(0, qc) @ W_dt.t()).float(), model)
            lse = torch.logsumexp(logits, dim=-1)
            nll = lse - logits.gather(1, tc[:, None])[:, 0]
            tot_nll += float(nll.sum().item())
        tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

    stats = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    all_nll = float(stats[0].item())
    all_bytes = int(round(float(stats[1].item())))
    if all_bytes <= 0:
        return 99.0, 0
    return (all_nll / math.log(2.0)) / float(all_bytes), all_bytes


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
    fit_docs,
    val_docs,
    out_dir: str,
    n_steps: int = 160,
    force_save: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    en_id = ctok.token_to_id("<tool_call>")
    ex_id = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")

    head = MultiScaleSessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] if model.c.get("arch") == "qwen3_kvsconv_ve_softcap" else model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    rng = np.random.default_rng((int(seed), 4321, int(rank)))

    fit_pool = list(fit_docs) if len(fit_docs) >= world else list(range(len(offs)))
    my_fit_docs = fit_pool[rank::world]
    if not my_fit_docs:
        my_fit_docs = [fit_pool[rank % len(fit_pool)]]

    cached_windows = []
    max_wins_per_rank = 18 if device.type == "cuda" else 4
    with torch.no_grad():
        for doc in my_fit_docs:
            if len(cached_windows) >= max_wins_per_rank:
                break
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 4:
                continue
            win_starts = [0]
            if n > T:
                win_starts.append(int(rng.integers(1, n - T + 1)))
            for w_lo in win_starts[:2]:
                if len(cached_windows) >= max_wins_per_rank:
                    break
                w_hi = min(n, w_lo + T)
                ids_np = np.asarray(toks[slo + w_lo : slo + w_hi], dtype=np.int64)
                tags_np = np.asarray(cats[slo + w_lo + 1 : slo + w_hi], dtype=np.uint8)
                qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
                if len(qi) == 0:
                    qi = np.arange(len(ids_np) - 1, dtype=np.int64)
                ids = torch.from_numpy(ids_np).to(device)
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                hf, hm = _forward_hidden(model, ids, rope, pos, dk, cu, et_id, return_mid=True)
                cached_windows.append((ids, qi, hf.detach(), hm.detach()))

    if not cached_windows:
        slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.asarray(toks[slo:shi], dtype=np.int64)).to(device)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            hf, hm = _forward_hidden(model, ids, rope, pos, dk, cu, et_id, return_mid=True)
        cached_windows.append((ids, np.arange(max(1, len(ids) - 1), dtype=np.int64), hf.detach(), hm.detach()))

    lr_max, lr_min = 2.5e-3, 2.5e-4
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.008, fused=(device.type == "cuda"))
    W = model.lm_head.weight.detach()
    q_batch = 192 if device.type == "cuda" else 32
    head.train()

    for it in range(int(n_steps)):
        prog = float(it) / float(max(1, n_steps - 1))
        cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        optim.param_groups[0]["lr"] = cur_lr

        w_idx = int(rng.integers(len(cached_windows)))
        ids, qi, hf, hm = cached_windows[w_idx]
        ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
        ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            lm = _apply_softcap_if_enabled((hf.index_select(0, ix) @ W.to(hf.dtype).t()).float(), model)
            tgt = ids.index_select(0, ix + 1)

        state = head.prepare(ids, hf, hm, eos_id=eos_id)
        nll, base = head(ids, ix, lm, state, target=tgt)
        optim.zero_grad(set_to_none=True)
        nll.mean().backward()
        if world > 1 and dist.is_initialized():
            flat_g = torch.cat([p.grad.reshape(-1) for p in head.parameters()])
            dist.all_reduce(flat_g, op=dist.ReduceOp.SUM)
            flat_g.mul_(1.0 / float(world))
            off_g = 0
            for p in head.parameters():
                numel = p.numel()
                p.grad.copy_(flat_g[off_g : off_g + numel].view_as(p))
                off_g += numel
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        optim.step()

    del cached_windows
    head.eval()

    eval_pool = list(val_docs) if len(val_docs) > 0 else fit_pool[:min(16, len(fit_pool))]
    my_val = eval_pool[rank::world]
    pb_lens = ctok.pb_lens
    tot_ptr_nll = 0.0
    tot_base_nll = 0.0
    tot_bytes = 0

    with torch.no_grad():
        for doc in my_val:
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while True:
                hi = min(n, lo + T)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                    hf, hm = _forward_hidden(model, ids, rope, pos, dk, cu, et_id, return_mid=True)
                    tc_ix = call_positions(ids, en_id, ex_id, et_id)
                    tc_set = set(tc_ix.cpu().tolist())
                    state = head.prepare(ids, hf, hm, eos_id=eos_id)
                    W_dt = W.to(hf.dtype)

                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt = ids.index_select(0, q_ix + 1)
                    in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)

                    for c0 in range(0, len(q_ix), 128):
                        qc = q_ix[c0 : c0 + 128]
                        tc = tgt[c0 : c0 + 128]
                        mc = in_tc[c0 : c0 + 128]
                        lm_c = _apply_softcap_if_enabled((hf.index_select(0, qc) @ W_dt.t()).float(), model)
                        p_nll, b_nll = head(ids, qc, lm_c, state, target=tc)
                        eff_nll = torch.where(mc, p_nll, b_nll)
                        tot_ptr_nll += float(eff_nll.sum().item())
                        tot_base_nll += float(b_nll.sum().item())
                    tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

    ev = torch.tensor([tot_ptr_nll, tot_base_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(ev, op=dist.ReduceOp.SUM)

    all_ptr_nll, all_base_nll, all_b = float(ev[0].item()), float(ev[1].item()), float(ev[2].item())
    ln2 = math.log(2.0)
    base_bpb = (all_base_nll / ln2) / max(1.0, all_b)
    ptr_bpb = (all_ptr_nll / ln2) / max(1.0, all_b)
    delta_bpb = ptr_bpb - base_bpb
    saved = bool(force_save or (all_b > 0 and ptr_bpb < base_bpb - 1e-5))
    elapsed = time.perf_counter() - t0

    if rank == 0:
        if saved:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        print(
            f"[pointer] fit_steps={n_steps} unseen_val_bytes={int(all_b)} "
            f"trunk_bpb={base_bpb:.6f} pointer_bpb={ptr_bpb:.6f} delta={delta_bpb:+.6f} "
            f"saved={saved} elapsed={elapsed:.2f}s",
            flush=True,
        )

    return head, {
        "trunk_bpb": round(base_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "delta_bpb": round(delta_bpb, 6),
        "val_bytes": int(round(all_b)),
        "saved": saved,
        "fit_s": round(elapsed, 2),
    }
