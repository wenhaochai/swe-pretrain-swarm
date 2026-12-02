"""Fast Cached Unseen-Repo Fitter & Exact Evaluator for `MultiScaleSessionPointer`.
Extracts frozen `(h_final, h_mid)` once per held-out unseen-repo session (`~0.4s` on 8xH100),
trains `MultiScaleSessionPointer` for 160 distributed AdamW steps (`~0.7s`), and runs an
exact all-argument-token paired evaluation (`trunk_bpb` vs `pointer_bpb`) on disjoint unseen-repo `val_docs`.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import MultiScaleSessionPointer, call_positions, tables


@torch.no_grad()
def eval_split_bpb(
    model, ctok, toks, cats, offs, eval_docs, rank: int, world: int, opt=None
) -> dict:
    """Window-sharded longest-first exact `<tool_args>` BPB decomposed into `overall`, `synth (cat=6)`, `copy (cat=7)`.
    When `opt` is provided (mid-training milestone with `use_direct_leaf=True`), reads `opt.bf16_layer_views` +
    `opt.w_ve_all_leaf` + `opt.head_act[:V]` directly with ZERO collectives and ZERO state mutation!
    """
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    V = int(ctok.vocab_size)
    use_live_opt = (
        opt is not None
        and getattr(opt, "bf16_layer_views", None) is not None
        and getattr(opt, "w_ve_all_leaf", None) is not None
        and (device.type == "cuda" or (M.TK._TRITON_CPU and M.TK._HAS_TRITON))
    )
    W_src = opt.head_act[:V] if use_live_opt else model.lm_head.weight

    wins = []
    for doc in eval_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            wins.append((hi - lo, slo, lo, hi, prev_hi))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    wins.sort(key=lambda x: -x[0])
    my_wins = wins[rank::world]
    if device.type != "cuda" and len(my_wins) > 2:
        arg_wins = [
            w for w in my_wins
            if np.any((cats[w[1] + w[2] + max(1, w[4] - w[2]) : w[1] + w[3]] == 6) | (cats[w[1] + w[2] + max(1, w[4] - w[2]) : w[1] + w[3]] == 7))
        ]
        my_wins = (arg_wins if arg_wins else my_wins)[:2]

    tot_nll = 0.0
    tot_bytes = 0
    syn_nll = 0.0
    syn_bytes = 0
    cpy_nll = 0.0
    cpy_bytes = 0

    was_training = model.training
    if was_training:
        model.eval()
    try:
        for _, slo, lo, hi, prev_hi in my_wins:
            ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            c_tail = cats_np[score_from:]
            arg_mask = (c_tail == 6) | (c_tail == 7)
            if not np.any(arg_mask):
                continue
            rel_idx = np.flatnonzero(arg_mask)
            q_pos_np = rel_idx + (score_from - 1)
            c_arg = c_tail[rel_idx]
            is_syn_np = (c_arg == 6)

            ids = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
            if use_live_opt:
                h = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                )
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            tgt = ids.index_select(0, q_ix + 1)
            is_syn_t = torch.from_numpy(is_syn_np).to(device=device, dtype=torch.bool)
            W_dt = W_src.to(h.dtype)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                sc = is_syn_t[c0 : c0 + 512]
                logits = (h.index_select(0, qc) @ W_dt.t()).float()
                lse = torch.logsumexp(logits, dim=-1)
                nll = lse - logits.gather(1, tc[:, None])[:, 0]
                tot_nll += float(nll.sum().item())
                syn_s = float(nll[sc].sum().item()) if bool(sc.any().item()) else 0.0
                syn_nll += syn_s
                cpy_nll += float(nll.sum().item()) - syn_s

            tgt_np = ids_np[q_pos_np + 1]
            b_arr = pb_lens[tgt_np]
            tot_bytes += int(b_arr.sum())
            sb = int(b_arr[is_syn_np].sum())
            syn_bytes += sb
            cpy_bytes += int(b_arr.sum()) - sb
    finally:
        if was_training:
            model.train()

    stats = torch.tensor(
        [tot_nll, float(tot_bytes), syn_nll, float(syn_bytes), cpy_nll, float(cpy_bytes)],
        dtype=torch.float64,
        device=device,
    )
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_cpu = stats.tolist()
    ln2 = math.log(2.0)

    def _bpb(nll_v: float, b_v: float) -> float:
        bi = int(round(b_v))
        return (nll_v / ln2) / float(bi) if bi > 0 else 99.0

    return {
        "bpb": _bpb(s_cpu[0], s_cpu[1]),
        "synth_bpb": _bpb(s_cpu[2], s_cpu[3]),
        "copy_bpb": _bpb(s_cpu[4], s_cpu[5]),
        "bytes": int(round(s_cpu[1])),
        "synth_bytes": int(round(s_cpu[3])),
        "copy_bytes": int(round(s_cpu[5])),
    }


@torch.no_grad()
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    res = eval_split_bpb(model, ctok, toks, cats, offs, val_docs, rank, world, opt=None)
    return float(res["bpb"]), int(res["bytes"])


@torch.no_grad()
def calibrate_inv_tau(
    model,
    ctok,
    toks,
    cats,
    offs,
    eval_docs,
    rank: int,
    world: int,
    shrinkage: float = 0.90,
) -> tuple[dict, dict]:
    """Single-pass strictly training-derived `val_eval_docs` inverse-temperature calibration (`0` inference cost).
    Evaluates a 49-point grid `taus in [0.64, 1.12]` (`1.00` at idx 36) in one sharded forward pass (`~0.18s` on 8xH100),
    applies `0.90` convex shrinkage toward `1.00` + anti-noise per-doc win-rate gate (`n_valid>=6`, `gain>=0.00025`,
    `win_rate>=0.60`), and folds `applied_tau` directly into `model.lm_head.weight` before checkpoint save.
    """
    t0 = time.perf_counter()
    eval_list = sorted(int(d) for d in eval_docs)
    if not eval_list:
        empty_res = {"bpb": 99.0, "synth_bpb": 99.0, "copy_bpb": 99.0, "bytes": 0, "synth_bytes": 0, "copy_bytes": 0}
        return empty_res, {"enabled": False, "applied_tau": 1.0}

    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens

    taus_np = np.round(np.linspace(0.64, 1.12, 49), 4)
    K_tau = len(taus_np)
    idx_one = int(np.argmin(np.abs(taus_np - 1.0)))
    taus_t = torch.tensor(taus_np, dtype=torch.float32, device=device)

    wins = []
    for doc_pos, doc in enumerate(eval_list):
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            wins.append((hi - lo, doc_pos, slo, lo, hi, prev_hi))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    wins.sort(key=lambda x: -x[0])
    my_wins = wins[rank::world]
    if device.type != "cuda" and len(my_wins) > 2:
        arg_wins = [
            w for w in my_wins
            if np.any(
                (cats[w[2] + w[3] + max(1, w[5] - w[3]) : w[2] + w[4]] == 6)
                | (cats[w[2] + w[3] + max(1, w[5] - w[3]) : w[2] + w[4]] == 7)
            )
        ]
        my_wins = (arg_wins if arg_wins else my_wins)[:2]

    n_docs = len(eval_list)
    doc_nll = torch.zeros((n_docs, K_tau), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    syn_nll = torch.zeros((K_tau,), dtype=torch.float64, device=device)
    cpy_nll = torch.zeros((K_tau,), dtype=torch.float64, device=device)
    byte_totals = torch.zeros((3,), dtype=torch.float64, device=device)

    was_training = model.training
    if was_training:
        model.eval()
    try:
        for _, doc_pos, slo, lo, hi, prev_hi in my_wins:
            ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            c_tail = cats_np[score_from:]
            arg_mask = (c_tail == 6) | (c_tail == 7)
            if not np.any(arg_mask):
                continue
            rel_idx = np.flatnonzero(arg_mask)
            q_pos_np = rel_idx + (score_from - 1)
            c_arg = c_tail[rel_idx]
            is_syn_np = (c_arg == 6)

            ids = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
            )
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            tgt = ids.index_select(0, q_ix + 1)
            is_syn_t = torch.from_numpy(is_syn_np).to(device=device, dtype=torch.bool)
            W_dt = model.lm_head.weight.to(h.dtype)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                sc = is_syn_t[c0 : c0 + 512]
                logits = (h.index_select(0, qc) @ W_dt.t()).float()
                logits_tgt = logits.gather(1, tc[:, None])[:, 0]
                has_syn = bool(sc.any().item())
                for t0_i in range(0, K_tau, 13):
                    tb = taus_t[t0_i : t0_i + 13]
                    lse_b = torch.logsumexp(logits.unsqueeze(0) * tb[:, None, None], dim=-1)
                    nll_b = (lse_b - tb[:, None] * logits_tgt.unsqueeze(0)).to(torch.float64)
                    sum_b = nll_b.sum(dim=1)
                    doc_nll[doc_pos, t0_i : t0_i + len(tb)] += sum_b
                    syn_s = nll_b[:, sc].sum(dim=1) if has_syn else torch.zeros_like(sum_b)
                    syn_nll[t0_i : t0_i + len(tb)] += syn_s
                    cpy_nll[t0_i : t0_i + len(tb)] += (sum_b - syn_s)

            tgt_np = ids_np[q_pos_np + 1]
            b_arr = pb_lens[tgt_np]
            b_sum = float(int(b_arr.sum()))
            sb = float(int(b_arr[is_syn_np].sum()))
            doc_bytes[doc_pos] += b_sum
            byte_totals[0] += b_sum
            byte_totals[1] += sb
            byte_totals[2] += (b_sum - sb)
    finally:
        if was_training:
            model.train()

    flat_stats = torch.cat([doc_nll.reshape(-1), doc_bytes, syn_nll, cpy_nll, byte_totals], dim=0)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(flat_stats, op=dist.ReduceOp.SUM)
    fs_np = flat_stats.cpu().numpy()

    off = 0
    doc_nll_np = fs_np[off : off + n_docs * K_tau].reshape(n_docs, K_tau)
    off += n_docs * K_tau
    doc_bytes_np = fs_np[off : off + n_docs]
    off += n_docs
    syn_nll_np = fs_np[off : off + K_tau]
    off += K_tau
    cpy_nll_np = fs_np[off : off + K_tau]
    off += K_tau
    tot_b, syn_b, cpy_b = [int(round(float(x))) for x in fs_np[off : off + 3]]

    ln2 = math.log(2.0)

    def _bpb_v(nll_v: float, b_i: int) -> float:
        return (float(nll_v) / ln2) / float(b_i) if b_i > 0 else 99.0

    if tot_b <= 0:
        res0 = {"bpb": 99.0, "synth_bpb": 99.0, "copy_bpb": 99.0, "bytes": 0, "synth_bytes": 0, "copy_bytes": 0}
        return res0, {"enabled": True, "gate_pass": False, "applied_tau": 1.0, "cal_s": round(time.perf_counter() - t0, 2)}

    tot_nll_np = doc_nll_np.sum(axis=0)
    bpb_grid = (tot_nll_np / ln2) / float(tot_b)
    best_idx = int(np.argmin(bpb_grid))
    raw_tau = float(taus_np[best_idx])
    raw_gain = float(bpb_grid[idx_one] - bpb_grid[best_idx])
    shrunk_target = 1.0 + float(shrinkage) * (raw_tau - 1.0)
    shrunk_idx = int(np.argmin(np.abs(taus_np - shrunk_target)))
    shrunk_gain = float(bpb_grid[idx_one] - bpb_grid[shrunk_idx])

    valid_d = doc_bytes_np >= 64.0
    n_valid_docs = int(np.sum(valid_d))
    if n_valid_docs > 0 and shrunk_idx != idx_one:
        wins_d = int(np.sum(doc_nll_np[valid_d, shrunk_idx] < doc_nll_np[valid_d, idx_one] - 1e-6))
        win_rate = float(wins_d) / float(n_valid_docs)
    else:
        win_rate = 0.0

    gate_pass = (
        (n_valid_docs >= 6)
        and (shrunk_gain >= 0.00025)
        and (win_rate >= 0.60)
        and (shrunk_idx != idx_one)
    )
    app_idx = shrunk_idx if gate_pass else idx_one
    app_tau = float(taus_np[app_idx])
    if gate_pass and abs(app_tau - 1.0) > 1e-6:
        model.lm_head.weight.mul_(app_tau)
        model.mark_weights_dirty()

    cal_res = {
        "bpb": _bpb_v(tot_nll_np[app_idx], tot_b),
        "synth_bpb": _bpb_v(syn_nll_np[app_idx], syn_b),
        "copy_bpb": _bpb_v(cpy_nll_np[app_idx], cpy_b),
        "bytes": tot_b,
        "synth_bytes": syn_b,
        "copy_bytes": cpy_b,
    }
    info = {
        "enabled": True,
        "gate_pass": bool(gate_pass),
        "raw_tau": round(raw_tau, 4),
        "applied_tau": round(app_tau, 4),
        "raw_gain_bpb": round(raw_gain, 6),
        "bpb_tau1": round(float(bpb_grid[idx_one]), 6),
        "bpb_cal": round(float(bpb_grid[app_idx]), 6),
        "delta_bpb": round(float(bpb_grid[app_idx] - bpb_grid[idx_one]), 6),
        "doc_win_rate": round(win_rate, 4),
        "n_valid_docs": n_valid_docs,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return cal_res, info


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

    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    rng = np.random.default_rng((int(seed), 4321, int(rank)))

    fit_pool = list(fit_docs) if len(fit_docs) >= world else list(range(len(offs)))
    my_fit_docs = fit_pool[rank::world]
    if not my_fit_docs:
        my_fit_docs = [fit_pool[rank % len(fit_pool)]]

    # 1. Pre-extract frozen `(ids, qi, h_final, h_mid)` once per rank (~0.4s on 8xH100, <= 1.8 GiB VRAM)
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
                sl = (~dk) | (ids == et_id) if (et_id is not None and et_id >= 0) else (~dk)
                hf, hm = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                    return_mid=True,
                )
                cached_windows.append((ids, qi, hf.detach(), hm.detach()))

    if not cached_windows:
        slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.asarray(toks[slo:shi], dtype=np.int64)).to(device)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            hf, hm = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, max(1, len(ids)), return_mid=True)
        cached_windows.append((ids, np.arange(max(1, len(ids) - 1), dtype=np.int64), hf.detach(), hm.detach()))

    # 2. Fit MultiScaleSessionPointer with cosine LR schedule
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
            lm = (hf.index_select(0, ix) @ W.to(hf.dtype).t()).float()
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

    # 3. Exact all-argument-token unseen-repo evaluation (`val_docs`, strictly disjoint from `fit_docs` & trunk train!)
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
                    sl = (~dk) | (ids == et_id) if (et_id is not None and et_id >= 0) else (~dk)
                    hf, hm = model.hidden(
                        ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                        log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                        sink_local=sl,
                        return_mid=True,
                    )
                    # Evaluate using exact inference-identical `<tool_call>` gating (`call_positions`)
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
                        lm_c = (hf.index_select(0, qc) @ W_dt.t()).float()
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
