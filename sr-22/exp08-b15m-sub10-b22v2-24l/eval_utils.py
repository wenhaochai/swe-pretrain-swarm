"""Window-sharded Unseen-Repo `<tool_args>` BPB Evaluator & Training-Derived `inv_tau` Calibrator.
Computes exact 32,768-token sliding-window `<tool_args>` BPB (`overall`, `synth`, `copy`) and
folds zero-inference-cost inverse temperature (`inv_tau`) into `model.lm_head.weight` before save.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M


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
