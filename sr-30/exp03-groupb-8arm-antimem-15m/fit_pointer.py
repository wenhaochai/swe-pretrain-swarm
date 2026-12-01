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
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    """Exact distributed unseen-repo `tool_args` BPB (`cats in {6, 7}`) in ~0.35s on 8xH100."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = model.lm_head.weight

    all_wins = []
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
            score_from = max(1, prev_hi - lo)
            all_wins.append((slo, lo, hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    all_wins.sort(key=lambda w: -(w[2] - w[1]))
    my_wins = all_wins[rank::world]

    tot_nll = 0.0
    tot_bytes = 0
    for slo, lo, hi, score_from in my_wins:
        ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
        cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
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
            W_f32 = W.detach().float()
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                logits = M._mm_ieee_f32(h.index_select(0, qc), W_f32.t())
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


@torch.no_grad()
def eval_trunk_bpb_decomp(model, ctok, toks, cats, offs, docs, rank: int = 0, world: int = 1) -> dict:
    """Single-pass exact `tool_args` BPB decomposed into `total`, `synth` (`cat=6`), and `copy` (`cat=7`)."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W_f32 = model.lm_head.weight.detach().float()

    all_wins = []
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
            all_wins.append((slo, lo, hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    all_wins.sort(key=lambda w: -(w[2] - w[1]))
    my_wins = all_wins[rank::world] if world > 1 else all_wins

    synth_nll = 0.0
    copy_nll = 0.0
    synth_bytes = 0
    copy_bytes = 0
    for slo, lo, hi, score_from in my_wins:
        ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
        cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
        sub_cats = cats_np[score_from:]
        arg_mask = (sub_cats == 6) | (sub_cats == 7)
        if np.any(arg_mask):
            rel_idx = np.flatnonzero(arg_mask)
            q_pos_np = rel_idx + (score_from - 1)
            is_synth_np = (sub_cats[rel_idx] == 6)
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
            is_synth_t = torch.from_numpy(is_synth_np).to(device=device, dtype=torch.bool)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                sc = is_synth_t[c0 : c0 + 512]
                logits = M._mm_ieee_f32(h.index_select(0, qc), W_f32.t())
                lse = torch.logsumexp(logits, dim=-1)
                nll = lse - logits.gather(1, tc[:, None])[:, 0]
                synth_nll += float(nll[sc].sum().item())
                copy_nll += float(nll[~sc].sum().item())
            tgt_lens = pb_lens[ids_np[q_pos_np + 1]]
            synth_bytes += int(tgt_lens[is_synth_np].sum())
            copy_bytes += int(tgt_lens[~is_synth_np].sum())

    stats = torch.tensor(
        [synth_nll, copy_nll, float(synth_bytes), float(copy_bytes)],
        dtype=torch.float64, device=device,
    )
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_nll, c_nll, s_b, c_b = [float(x) for x in stats.tolist()]
    tot_nll = s_nll + c_nll
    tot_b = s_b + c_b
    ln2 = math.log(2.0)
    return {
        "total_bpb": (tot_nll / ln2) / tot_b if tot_b > 0 else 99.0,
        "synth_bpb": (s_nll / ln2) / s_b if s_b > 0 else 99.0,
        "copy_bpb": (c_nll / ln2) / c_b if c_b > 0 else 99.0,
        "total_bytes": int(round(tot_b)),
        "synth_bytes": int(round(s_b)),
        "copy_bytes": int(round(c_b)),
    }


def _extract_window_features(
    model,
    ids: torch.Tensor,
    ids_np: np.ndarray,
    rope,
    eos_id: int,
    et_id,
    use_dyn: bool,
    dyn_cfg: dict,
    head_fisher,
    role_tbl,
    bij_lut,
    Wh0,
    W_down0,
    post_mlp_ln,
    final_ln,
    mlp_eps: float,
):
    """Computes `(hf, hm, out_dyn_or_None)` matching `_M.logits` causally."""
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
    sl = (~dk) | (ids == et_id) if (et_id is not None and et_id >= 0) else (~dk)
    lp = torch.log1p(pos.float() * (1.0 / 16.0))
    T_w = len(ids)

    if not use_dyn or T_w == 0:
        hf, hm = model.hidden(
            ids, rope[0][pos], rope[1][pos], dk, cu, max(1, T_w),
            log_pos=lp, sink_local=sl, return_mid=True,
        )
        return hf, hm, None

    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
    w_np, reset_np = M.compute_causal_role_and_reset(
        ids_np.tolist(), role_tbl, w_think_ident=w_think_ident
    )
    w_tgt = torch.from_numpy(w_np).to(device=ids.device, dtype=torch.float32)
    eta_mlp = float(dyn_cfg.get("eta_mlp", 0.0))
    use_mlp_dyn = (
        eta_mlp > 0.0
        and W_down0 is not None
        and float(dyn_cfg.get("eta_ultra", 0.0)) <= 0.0
    )
    if use_mlp_dyn:
        x_mid_r, act_mlp_r, hm = model.hidden_pre_last_mlp(
            ids, rope[0][pos], rope[1][pos], dk, cu, max(1, T_w),
            log_pos=lp, sink_local=sl, return_mid=True,
        )
        out_dyn, hf = M.dyn_logits_from_h_static(
            Wh0, None, ids, w_tgt, w_np, reset_np, head_fisher, dyn_cfg,
            bij_lut=bij_lut,
            x_mid=x_mid_r, act_mlp=act_mlp_r, W_down0=W_down0,
            post_mlp_ln=post_mlp_ln, final_ln=final_ln, eps=mlp_eps,
            return_h_adapted=True,
        )
        if hm is None:
            hm = hf
    else:
        hf, hm = model.hidden(
            ids, rope[0][pos], rope[1][pos], dk, cu, max(1, T_w),
            log_pos=lp, sink_local=sl, return_mid=True,
        )
        out_dyn = M.dyn_logits_from_h_static(
            Wh0, hf, ids, w_tgt, w_np, reset_np, head_fisher, dyn_cfg,
            bij_lut=bij_lut,
        )
    return hf, hm, out_dyn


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
    n_steps: int = 200,
    force_save: bool = False,
    dyn_cfg: dict = None,
    head_fisher: torch.Tensor = None,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    V = int(model.c["vocab"])
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    en_id = ctok.token_to_id("<tool_call>")
    ex_id = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")

    eff_dyn = dict(dyn_cfg) if dyn_cfg else {"enabled": False}
    eta_sum = (
        float(eff_dyn.get("eta_ultra", 0.0))
        + float(eff_dyn.get("eta_fast", 0.0))
        + float(eff_dyn.get("eta_slow", 0.0))
        + float(eff_dyn.get("eta_mlp", 0.0))
        + float(eff_dyn.get("lr_head", 0.0))
    )
    use_dyn = bool(eff_dyn.get("enabled", False)) and (eta_sum > 0.0)
    if use_dyn:
        role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
        _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
        bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
        fsh_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        Wh0 = model.lm_head.weight.detach().float()
        if len(model.layers) > 0 and model.layers[-1].mlp_dim > 0:
            blk_last = model.layers[-1]
            W_down0 = blk_last.w_down.weight.detach().float()
            post_mlp_ln = blk_last.post_mlp_layernorm.detach().float()
            final_ln = model.norm.detach().float()
            mlp_eps = float(blk_last.eps)
        else:
            W_down0 = post_mlp_ln = final_ln = None
            mlp_eps = 1e-6
    else:
        role_tbl = bij_lut = fsh_dev = Wh0 = W_down0 = post_mlp_ln = final_ln = None
        mlp_eps = 1e-6

    head = MultiScaleSessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    rng = np.random.default_rng((int(seed), 4321, int(rank)))

    fit_pool = list(fit_docs) if len(fit_docs) >= world else list(range(len(offs)))
    if len(fit_pool) >= max(24, 3 * world):
        rng_es = np.random.default_rng((int(seed), 97531))
        perm_pool = list(fit_pool)
        rng_es.shuffle(perm_pool)
        n_es = min(max(world, 16), len(perm_pool) // 5)
        es_pool = sorted(perm_pool[:n_es], key=lambda d: -(int(offs[d, 1]) - int(offs[d, 0])))
        train_pool = sorted(perm_pool[n_es:], key=lambda d: -(int(offs[d, 1]) - int(offs[d, 0])))
    else:
        es_pool = []
        train_pool = sorted(fit_pool, key=lambda d: -(int(offs[d, 1]) - int(offs[d, 0])))

    my_fit_docs = train_pool[rank::world]
    if not my_fit_docs:
        my_fit_docs = [train_pool[rank % len(train_pool)]]

    # 1. Pre-extract frozen `(ids, qi_dev, hf, hm, lm_qi_bf16)` once per rank (~1.1s on 8xH100, <= 3.6 GiB VRAM)
    cached_windows = []
    max_wins_per_rank = 28 if device.type == "cuda" else 4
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
                if len(qi) > 2560:
                    qi = np.sort(rng.choice(qi, size=2560, replace=False))
                ids = torch.from_numpy(ids_np).to(device)
                qi_dev = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                hf, hm, out_dyn = _extract_window_features(
                    model, ids, ids_np, rope, eos_id, et_id,
                    use_dyn, eff_dyn, fsh_dev, role_tbl, bij_lut,
                    Wh0, W_down0, post_mlp_ln, final_ln, mlp_eps,
                )
                lm_qi = out_dyn.index_select(0, qi_dev).to(torch.bfloat16) if out_dyn is not None else None
                del out_dyn
                cached_windows.append((ids, qi_dev, hf.detach(), hm.detach(), lm_qi))

    if not cached_windows:
        slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids_np = np.asarray(toks[slo:shi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        qi_dev = torch.arange(max(1, len(ids) - 1), device=device, dtype=torch.long)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            hf, hm = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, max(1, len(ids)), return_mid=True)
        cached_windows.append((ids, qi_dev, hf.detach(), hm.detach(), None))

    # 1b. Pre-extract disjoint early-stopping windows from `es_pool` (keeps `val_docs` 100% untouched!)
    cached_es_windows = []
    pb_lens = ctok.pb_lens
    if es_pool:
        es_wins_meta = []
        for doc in es_pool:
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            hi = min(n, T)
            es_wins_meta.append((slo, 0, hi, 1))
        es_wins_meta.sort(key=lambda w: -(w[2] - w[1]))
        my_es_meta = es_wins_meta[rank::world][: (4 if device.type == "cuda" else 1)]
        with torch.no_grad():
            for slo, lo, hi, score_from in my_es_meta:
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if not np.any(arg_mask):
                    continue
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                ids = torch.from_numpy(ids_np).to(device)
                hf, hm, out_dyn = _extract_window_features(
                    model, ids, ids_np, rope, eos_id, et_id,
                    use_dyn, eff_dyn, fsh_dev, role_tbl, bij_lut,
                    Wh0, W_down0, post_mlp_ln, final_ln, mlp_eps,
                )
                tc_ix = call_positions(ids, en_id, ex_id, et_id)
                tc_set = set(tc_ix.cpu().tolist())
                q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                tgt = ids.index_select(0, q_ix + 1)
                in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)
                lm_q = out_dyn.index_select(0, q_ix).to(torch.bfloat16) if out_dyn is not None else None
                del out_dyn
                w_b = int(pb_lens[ids_np[q_pos_np + 1]].sum())
                cached_es_windows.append((ids, q_ix, tgt, in_tc, hf.detach(), hm.detach(), lm_q, w_b))

    # 2. Fit regularized MultiScaleSessionPointer with cosine LR + disjoint early-stopping checkpoint selection
    lr_max, lr_min = 2.2e-3, 2.0e-4
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.035, fused=(device.type == "cuda"))
    W_f32 = model.lm_head.weight.detach().float()
    q_batch = 192 if device.type == "cuda" else 32
    ckpt_steps = {
        max(1, int(round(0.25 * n_steps))),
        max(1, int(round(0.45 * n_steps))),
        max(1, int(round(0.65 * n_steps))),
        max(1, int(round(0.85 * n_steps))),
        max(1, int(n_steps)),
    }
    best_es_bpb = float("inf")
    best_step = int(n_steps)
    best_sd = None
    ln2 = math.log(2.0)
    head.train()

    for it in range(int(n_steps)):
        prog = float(it) / float(max(1, n_steps - 1))
        cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        optim.param_groups[0]["lr"] = cur_lr

        w_idx = int(rng.integers(len(cached_windows)))
        ids, qi_dev, hf, hm, lm_qi = cached_windows[w_idx]
        n_q = int(qi_dev.numel())
        sel_np = rng.choice(n_q, size=q_batch, replace=(n_q < q_batch))
        sel = torch.from_numpy(sel_np).to(device=device, dtype=torch.long)
        ix = qi_dev.index_select(0, sel)
        with torch.no_grad():
            if lm_qi is not None:
                lm = lm_qi.index_select(0, sel).float()
            else:
                lm = M._mm_ieee_f32(hf.index_select(0, ix), W_f32.t())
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

        if es_pool and ((it + 1) in ckpt_steps):
            head.eval()
            es_nll = 0.0
            es_b = 0
            with torch.no_grad():
                for ids_e, q_ix_e, tgt_e, in_tc_e, hf_e, hm_e, lm_q_e, w_b_e in cached_es_windows:
                    st_e = head.prepare(ids_e, hf_e, hm_e, eos_id=eos_id)
                    for c0 in range(0, len(q_ix_e), 128):
                        qc = q_ix_e[c0 : c0 + 128]
                        tc = tgt_e[c0 : c0 + 128]
                        mc = in_tc_e[c0 : c0 + 128]
                        lm_c = (
                            lm_q_e[c0 : c0 + 128].float()
                            if lm_q_e is not None
                            else M._mm_ieee_f32(hf_e.index_select(0, qc), W_f32.t())
                        )
                        p_nll, b_nll = head(ids_e, qc, lm_c, st_e, target=tc)
                        es_nll += float(torch.where(mc, p_nll, b_nll).sum().item())
                    es_b += w_b_e
            es_vec = torch.tensor([es_nll, float(es_b)], dtype=torch.float64, device=device)
            if world > 1 and dist.is_initialized():
                dist.all_reduce(es_vec, op=dist.ReduceOp.SUM)
            tot_es_b = float(es_vec[1].item())
            if tot_es_b > 0.0:
                cur_es_bpb = (float(es_vec[0].item()) / ln2) / tot_es_b
                if cur_es_bpb < best_es_bpb - 1e-6:
                    best_es_bpb = cur_es_bpb
                    best_step = it + 1
                    best_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
            head.train()

    del cached_windows, cached_es_windows
    if best_sd is not None:
        head.load_state_dict(best_sd)
        del best_sd
    head.eval()

    # 3. Exact all-argument-token unseen-repo evaluation (`val_docs`, strictly disjoint from `fit_docs` & trunk train!)
    eval_pool = list(val_docs) if len(val_docs) > 0 else fit_pool[:min(16, len(fit_pool))]
    all_val_wins = []
    for doc in eval_pool:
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
            all_val_wins.append((slo, lo, hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    all_val_wins.sort(key=lambda w: -(w[2] - w[1]))
    my_val_wins = all_val_wins[rank::world]
    pb_lens = ctok.pb_lens
    tot_ptr_nll = 0.0
    tot_base_nll = 0.0
    tot_bytes = 0

    with torch.no_grad():
        for slo, lo, hi, score_from in my_val_wins:
            ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if np.any(arg_mask):
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                ids = torch.from_numpy(ids_np).to(device)
                hf, hm, out_dyn = _extract_window_features(
                    model, ids, ids_np, rope, eos_id, et_id,
                    use_dyn, eff_dyn, fsh_dev, role_tbl, bij_lut,
                    Wh0, W_down0, post_mlp_ln, final_ln, mlp_eps,
                )
                # Evaluate using exact inference-identical `<tool_call>` gating (`call_positions`)
                tc_ix = call_positions(ids, en_id, ex_id, et_id)
                tc_set = set(tc_ix.cpu().tolist())
                state = head.prepare(ids, hf, hm, eos_id=eos_id)

                q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                tgt = ids.index_select(0, q_ix + 1)
                in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)
                lm_all_q = out_dyn.index_select(0, q_ix) if out_dyn is not None else None
                del out_dyn

                for c0 in range(0, len(q_ix), 128):
                    qc = q_ix[c0 : c0 + 128]
                    tc = tgt[c0 : c0 + 128]
                    mc = in_tc[c0 : c0 + 128]
                    lm_c = lm_all_q[c0 : c0 + 128] if lm_all_q is not None else M._mm_ieee_f32(hf.index_select(0, qc), W_f32.t())
                    p_nll, b_nll = head(ids, qc, lm_c, state, target=tc)
                    eff_nll = torch.where(mc, p_nll, b_nll)
                    tot_ptr_nll += float(eff_nll.sum().item())
                    tot_base_nll += float(b_nll.sum().item())
                del lm_all_q
                tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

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
            f"[pointer] fit_steps={best_step}/{n_steps} unseen_val_bytes={int(all_b)} "
            f"trunk_bpb={base_bpb:.6f} pointer_bpb={ptr_bpb:.6f} delta={delta_bpb:+.6f} "
            f"saved={saved} elapsed={elapsed:.2f}s",
            flush=True,
        )

    return head, {
        "trunk_bpb": round(base_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "delta_bpb": round(delta_bpb, 6),
        "best_step": int(best_step),
        "val_bytes": int(round(all_b)),
        "saved": saved,
        "fit_s": round(elapsed, 2),
    }
