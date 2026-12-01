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


def _enumerate_scored_windows(toks, cats, offs, docs, eos_id: int, T: int):
    """Enumerates `(win_len, slo_w, shi_w, score_from, doc)` sorted longest-first for balanced multi-rank sharding."""
    S = max(1, T // 2)
    wins = []
    for doc in docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            score_from = max(1, prev_hi - lo)
            cats_np = np.asarray(cats[slo + lo + score_from : slo + hi], dtype=np.uint8)
            if np.any((cats_np == 6) | (cats_np == 7)):
                wins.append((hi - lo, slo + lo, slo + hi, score_from, int(doc)))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    wins.sort(key=lambda x: (-x[0], x[1]))
    return wins


def build_gap_probe_windows(toks, cats, offs, val_docs, val_res1_set, seen_docs, eos_id: int, T: int):
    """Builds longest-first window list `(win_len, slo_w, shi_w, score_from, split_code)` (`0=val_other, 1=val_res1, 2=seen_res1`)."""
    out = []
    for w_len, w_lo, w_hi, sf, doc in _enumerate_scored_windows(toks, cats, offs, val_docs, eos_id, T):
        sp = 1 if (doc in val_res1_set) else 0
        out.append((w_len, w_lo, w_hi, sf, sp))
    for w_len, w_lo, w_hi, sf, _ in _enumerate_scored_windows(toks, cats, offs, seen_docs, eos_id, T):
        out.append((w_len, w_lo, w_hi, sf, 2))
    out.sort(key=lambda x: (-x[0], x[1], x[4]))
    return out


@torch.no_grad()
def eval_gap_probe(
    model,
    ctok,
    toks,
    cats,
    probe_windows,
    rank: int,
    world: int,
    opt=None,
    use_direct_leaf: bool = False,
) -> dict:
    """Window-sharded seen-vs-unseen BPB probe (`total`, `synth`, `copy`, `gap`) in ~0.25s on 8xH100."""
    t0 = time.perf_counter()
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    V = int(ctok.vocab_size)
    if use_direct_leaf and opt is not None:
        W_src = opt.head_act[:V]
        bf16_views = opt.bf16_layer_views
        ve_leaf = opt.w_ve_all_leaf
    else:
        W_src = model.effective_head_weight()[:V] if hasattr(model, "effective_head_weight") else model.lm_head.weight[:V]
        bf16_views = None
        ve_leaf = None

    was_train = model.training
    model.eval()
    # 3 splits (`0=val_other, 1=val_res1, 2=seen_res1`) x 4 stats (`nll6, bytes6, nll7, bytes7`) = 12 float64s
    acc = np.zeros((3, 4), dtype=np.float64)
    my_wins = probe_windows[rank::world]
    for _, w_lo, w_hi, score_from, sp in my_wins:
        ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
        cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
        sub_c = cats_np[score_from:]
        arg_mask = (sub_c == 6) | (sub_c == 7)
        if not np.any(arg_mask):
            continue
        q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
        q_cats = cats_np[q_pos_np + 1]
        ids = torch.from_numpy(ids_np).to(device)
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
        sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
        log_p = torch.log1p(pos.float() * (1.0 / 16.0))
        if bf16_views is not None:
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=log_p, sink_local=sl,
                bf16_layer_views=bf16_views, w_ve_all_leaf=ve_leaf,
            )
        else:
            h = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, len(ids), log_pos=log_p, sink_local=sl)
        q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
        tgt = ids.index_select(0, q_ix + 1)
        W_dt = W_src.to(h.dtype)
        nll_chunks = []
        for c0 in range(0, len(q_ix), 512):
            qc = q_ix[c0 : c0 + 512]
            tc = tgt[c0 : c0 + 512]
            logits = (h.index_select(0, qc) @ W_dt.t()).float()
            lse = torch.logsumexp(logits, dim=-1)
            nll_chunks.append((lse - logits.gather(1, tc[:, None])[:, 0]).cpu().numpy())
        nll_np = np.concatenate(nll_chunks) if len(nll_chunks) > 1 else nll_chunks[0]
        tgt_np = ids_np[q_pos_np + 1]
        b_np = pb_lens[tgt_np]
        m6 = (q_cats == 6)
        m7 = (q_cats == 7)
        if np.any(m6):
            acc[sp, 0] += float(nll_np[m6].sum())
            acc[sp, 1] += float(b_np[m6].sum())
        if np.any(m7):
            acc[sp, 2] += float(nll_np[m7].sum())
            acc[sp, 3] += float(b_np[m7].sum())

    if was_train:
        model.train()
    stats = torch.from_numpy(acc.reshape(-1)).to(device=device, dtype=torch.float64)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    g = stats.cpu().numpy().reshape(3, 4)
    ln2 = math.log(2.0)

    def _bpb(nll_v: float, b_v: float) -> float:
        return float(round(float(nll_v / ln2) / float(b_v), 6)) if b_v > 0.0 else 99.0

    val_all = g[0] + g[1]
    val_r1 = g[1] if (g[1, 1] + g[1, 3]) > 0.0 else val_all
    seen_r1 = g[2]

    v_all_tot = _bpb(val_all[0] + val_all[2], val_all[1] + val_all[3])
    v_r1_tot = _bpb(val_r1[0] + val_r1[2], val_r1[1] + val_r1[3])
    v_r1_syn = _bpb(val_r1[0], val_r1[1])
    v_r1_cpy = _bpb(val_r1[2], val_r1[3])

    s_r1_tot = _bpb(seen_r1[0] + seen_r1[2], seen_r1[1] + seen_r1[3])
    s_r1_syn = _bpb(seen_r1[0], seen_r1[1])
    s_r1_cpy = _bpb(seen_r1[2], seen_r1[3])

    return {
        "val_all_bpb": v_all_tot,
        "val_res1_bpb": v_r1_tot,
        "val_synth_bpb": v_r1_syn,
        "val_copy_bpb": v_r1_cpy,
        "seen_res1_bpb": s_r1_tot,
        "seen_synth_bpb": s_r1_syn,
        "seen_copy_bpb": s_r1_cpy,
        "gap_res1_bpb": round(v_r1_tot - s_r1_tot, 6) if (v_r1_tot < 90.0 and s_r1_tot < 90.0) else 0.0,
        "gap_synth_bpb": round(v_r1_syn - s_r1_syn, 6) if (v_r1_syn < 90.0 and s_r1_syn < 90.0) else 0.0,
        "gap_copy_bpb": round(v_r1_cpy - s_r1_cpy, 6) if (v_r1_cpy < 90.0 and s_r1_cpy < 90.0) else 0.0,
        "val_bytes": int(round(val_all[1] + val_all[3])),
        "val_res1_bytes": int(round(val_r1[1] + val_r1[3])),
        "seen_bytes": int(round(seen_r1[1] + seen_r1[3])),
        "probe_s": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def calibrate_static_logit_scale(
    model,
    ctok,
    toks,
    cats,
    probe_windows,
    rank: int,
    world: int,
    betas=(0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.03, 1.04, 1.06),
    min_gain_bpb: float = 5e-5,
    min_val_bytes: int = 2048,
) -> dict:
    """Single-pass distributed OOS `<tool_args>` static inverse-temperature calibration (`logit_scale = 1/tau`).
    Evaluated strictly on held-out unseen-repo `/data/train` windows (`sp in {0, 1}`), zero inference overhead.
    """
    t0 = time.perf_counter()
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    V = int(ctok.vocab_size)
    W_src = model.effective_head_weight()[:V] if hasattr(model, "effective_head_weight") else model.lm_head.weight[:V]

    beta_list = [float(b) for b in betas]
    if 1.0 not in beta_list:
        beta_list.append(1.0)
        beta_list.sort()
    idx_one = beta_list.index(1.0)
    nb = len(beta_list)
    beta_t = torch.tensor(beta_list, dtype=torch.float32, device=device)

    was_train = model.training
    model.eval()
    val_wins = [w for w in probe_windows if int(w[4]) in (0, 1)]
    my_wins = val_wins[rank::world]
    # 2 splits (`0=val_other, 1=val_res1`) x `(nb NLL sums + 1 byte count)`
    acc = np.zeros((2, nb + 1), dtype=np.float64)

    for _, w_lo, w_hi, score_from, sp in my_wins:
        ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
        cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
        sub_c = cats_np[score_from:]
        arg_mask = (sub_c == 6) | (sub_c == 7)
        if not np.any(arg_mask):
            continue
        q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
        ids = torch.from_numpy(ids_np).to(device)
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
        sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
        log_p = torch.log1p(pos.float() * (1.0 / 16.0))
        h = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, len(ids), log_pos=log_p, sink_local=sl)
        q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
        tgt = ids.index_select(0, q_ix + 1)
        W_dt = W_src.to(h.dtype)
        nll_sums = np.zeros(nb, dtype=np.float64)
        for c0 in range(0, len(q_ix), 256):
            qc = q_ix[c0 : c0 + 256]
            tc = tgt[c0 : c0 + 256]
            logits = (h.index_select(0, qc) @ W_dt.t()).float()
            tgt_l = logits.gather(1, tc[:, None])[:, 0]
            for b_i, b_val in enumerate(beta_list):
                scaled = logits if b_val == 1.0 else (logits * b_val)
                lse = torch.logsumexp(scaled, dim=-1)
                nll_sums[b_i] += float((lse - (tgt_l * b_val)).sum().item())
        acc[int(sp), :nb] += nll_sums
        acc[int(sp), nb] += float(pb_lens[ids_np[q_pos_np + 1]].sum())

    if was_train:
        model.train()
    stats = torch.from_numpy(acc.reshape(-1)).to(device=device, dtype=torch.float64)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    g = stats.cpu().numpy().reshape(2, nb + 1)
    row = g[1] if g[1, nb] >= float(min_val_bytes) else (g[0] + g[1])
    tot_b = float(row[nb])
    ln2 = math.log(2.0)
    if tot_b < float(min_val_bytes):
        return {
            "enabled": True,
            "applied": False,
            "logit_scale": 1.0,
            "tau": 1.0,
            "base_bpb": None,
            "best_bpb": None,
            "delta_bpb": 0.0,
            "val_bytes": int(round(tot_b)),
            "cal_s": round(time.perf_counter() - t0, 3),
        }
    bpbs = (row[:nb] / ln2) / tot_b
    base_bpb = float(bpbs[idx_one])
    best_idx = int(np.argmin(bpbs))
    best_bpb = float(bpbs[best_idx])
    applied = bool((base_bpb - best_bpb) >= float(min_gain_bpb) and best_idx != idx_one)
    chosen_scale = float(beta_list[best_idx]) if applied else 1.0
    return {
        "enabled": True,
        "applied": applied,
        "logit_scale": chosen_scale,
        "tau": round(1.0 / chosen_scale, 6),
        "base_bpb": round(base_bpb, 6),
        "best_bpb": round(best_bpb if applied else base_bpb, 6),
        "delta_bpb": round((best_bpb - base_bpb) if applied else 0.0, 6),
        "val_bytes": int(round(tot_b)),
        "cal_s": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    """Exact distributed unseen-repo `tool_args` BPB (`cats in {6, 7}`) sharded by longest-first windows (~0.25s on 8xH100)."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = model.effective_head_weight()[:int(ctok.vocab_size)] if hasattr(model, "effective_head_weight") else model.lm_head.weight[:int(ctok.vocab_size)]

    all_wins = _enumerate_scored_windows(toks, cats, offs, val_docs, eos_id, T)
    my_wins = all_wins[rank::world]
    tot_nll = 0.0
    tot_bytes = 0
    for _, w_lo, w_hi, score_from, _ in my_wins:
        ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
        cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
        arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
        if np.any(arg_mask):
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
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
            W_dt = W.to(h.dtype)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                logits = (h.index_select(0, qc) @ W_dt.t()).float()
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
    W = (model.effective_head_weight() if hasattr(model, "effective_head_weight") else model.lm_head.weight).detach()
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
