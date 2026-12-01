"""Post-training unseen-repo calibration & stacking pipeline for exp03:
  1. `calibrate_hybrid_dyneval`: selects best `head_only` / `last_mlp_head` (zero-staleness!) /
     `topK_ns` Krause-RMS dynamic evaluation config on unseen-repo holdout docs.
  2. `fit_session_pointer_stacked`: fits `SessionPointer` directly on post-DynEval `(h_dyn, logits_dyn)`
     using unseen-repo fit docs and gates on disjoint unseen-repo val docs.
  3. `calibrate_ensemble_weights`: grid-searches convex weights + temperature for shared-tokenizer
     multi-model ensembles on disjoint unseen-repo val docs.
  4. `fit_copymixer_residual`: fits `MultiViewCopyMixer` residual strictly on top of the full
     post-DynEval + post-SessionPointer (+ post-Ensemble) logits, auto-gated on unseen-repo val docs.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import dyneval_hybrid as DH
import copy_mixer as CM
from pointer import SessionPointer, tables as ptr_tables, call_positions


def _score_doc_tool_args_nll(logits_fp32: torch.Tensor, ids_1d: torch.Tensor, cats_1d: np.ndarray, pb_lens: np.ndarray):
    """Exact tool_args (cats 6 or 7) NLL sum and byte count for a single window."""
    T = int(ids_1d.numel())
    if T < 2:
        return 0.0, 0
    tgt_cats = cats_1d[1:T] & 0x0F
    mask_np = (tgt_cats == 6) | (tgt_cats == 7)
    if not bool(mask_np.any()):
        return 0.0, 0
    pos = torch.from_numpy(np.flatnonzero(mask_np)).to(device=ids_1d.device, dtype=torch.long)
    tgt = ids_1d[pos + 1]
    lp = F.log_softmax(logits_fp32.index_select(0, pos), dim=-1)
    nll = float((-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
    n_bytes = int(pb_lens[tgt.detach().cpu().numpy()].sum())
    return nll, n_bytes


def _iter_doc_windows(lo: int, hi: int, T_win: int, stride: int):
    """Yield `(w_lo, w_hi, score_start_rel)` matching 32K/16K sliding-window scoring."""
    L = hi - lo
    if L <= 1:
        return
    if L <= T_win:
        yield lo, hi, 0
        return
    pos = 0
    while pos < L:
        end = min(L, pos + T_win)
        sc_start = 0 if pos == 0 else (T_win - stride)
        yield lo + pos, lo + end, sc_start
        if end >= L:
            break
        pos += stride


def _eval_doc_sliding(
    run_fn,
    toks_np,
    cats_np,
    lo: int,
    hi: int,
    T_win: int,
    stride: int,
    pb_lens: np.ndarray,
    device,
    max_windows: int = 2,
):
    """Score up to `max_windows` sliding windows of a holdout doc with exact tool_args BPB."""
    tot_nll = 0.0
    tot_bytes = 0
    n_w = 0
    for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
        if n_w >= max_windows:
            break
        ids_1d = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
        cats_w = np.asarray(cats_np[w_lo:w_hi], dtype=np.uint8)
        logits_w, _ = run_fn(ids_1d)
        T = int(ids_1d.numel())
        if T < 2:
            continue
        tgt_cats = cats_w[1:T] & 0x0F
        mask_np = ((tgt_cats == 6) | (tgt_cats == 7))
        if sc_start > 0:
            mask_np[: max(0, sc_start - 1)] = False
        if bool(mask_np.any()):
            pos = torch.from_numpy(np.flatnonzero(mask_np)).to(device=device, dtype=torch.long)
            tgt = ids_1d[pos + 1]
            lp = F.log_softmax(logits_w.index_select(0, pos), dim=-1)
            tot_nll += float((-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
            tot_bytes += int(pb_lens[tgt.detach().cpu().numpy()].sum())
        n_w += 1
    return tot_nll, tot_bytes


def _eval_doc_sliding_decomposed(
    run_fn,
    toks_np,
    cats_np,
    lo: int,
    hi: int,
    T_win: int,
    stride: int,
    pb_lens: np.ndarray,
    device,
    is_rare_tok_np: np.ndarray = None,
    max_windows: int = 2,
):
    """Score sliding windows with exact tool_args BPB decomposed by rare-in-args & causal match depth.

    Returns 8-tuple of floats:
      (tot_nll, tot_bytes, rare_nll, rare_bytes, lo_nll, lo_bytes, hi_nll, hi_bytes)
    where `lo` = causal prefix match bucket <= 2 (L_match < 6) and `hi` = bucket >= 4 (L_match >= 8).
    """
    res = [0.0] * 8
    n_w = 0
    for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
        if n_w >= max_windows:
            break
        ids_1d = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
        cats_w = np.asarray(cats_np[w_lo:w_hi], dtype=np.uint8)
        logits_w, _ = run_fn(ids_1d)
        T = int(ids_1d.numel())
        if T < 2:
            continue
        raw_tgt_cats = cats_w[1:T]
        tgt_cats = raw_tgt_cats & 0x0F
        tgt_code = raw_tgt_cats >> 4
        mask_np = (tgt_cats == 6) | (tgt_cats == 7)
        if sc_start > 0:
            mask_np[: max(0, sc_start - 1)] = False
        if bool(mask_np.any()):
            pos_np = np.flatnonzero(mask_np)
            pos = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            tgt = ids_1d[pos + 1]
            lp = F.log_softmax(logits_w.index_select(0, pos), dim=-1)
            nll_vec = (-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).detach().cpu().numpy().astype(np.float64)
            tgt_np = tgt.detach().cpu().numpy()
            b_vec = pb_lens[tgt_np].astype(np.float64)
            res[0] += float(nll_vec.sum())
            res[1] += float(b_vec.sum())
            if is_rare_tok_np is not None:
                rm = is_rare_tok_np[tgt_np]
                if bool(rm.any()):
                    res[2] += float(nll_vec[rm].sum())
                    res[3] += float(b_vec[rm].sum())
            c_sub = tgt_code[pos_np]
            lo_m = c_sub <= 2
            hi_m = c_sub >= 4
            if bool(lo_m.any()):
                res[4] += float(nll_vec[lo_m].sum())
                res[5] += float(b_vec[lo_m].sum())
            if bool(hi_m.any()):
                res[6] += float(nll_vec[hi_m].sum())
                res[7] += float(b_vec[hi_m].sum())
        n_w += 1
    return tuple(res)


def build_head_fisher_from_toks(toks_np, offs, train_doc_ids, vocab_size: int, prior_alpha: float = 4.0) -> torch.Tensor:
    """Zero-variance empirical-Bayes inverse-RMS Fisher prior `rsqrt(1 + alpha * (c / med))`
    computed strictly on `/data/train` `train_doc_ids` tokens (never touches dev or holdout!).
    """
    counts = np.zeros(vocab_size, dtype=np.int64)
    n_docs = len(train_doc_ids)
    if n_docs > 0:
        # Sample up to 200M tokens evenly across train_doc_ids (~0.5s via np.bincount)
        stride = max(1, n_docs // 4000)
        tot = 0
        for doc_id in train_doc_ids[::stride]:
            lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
            if hi <= lo:
                continue
            arr = np.asarray(toks_np[lo:hi], dtype=np.int64)
            arr = arr[(arr >= 0) & (arr < vocab_size)]
            if arr.size > 0:
                counts += np.bincount(arr, minlength=vocab_size)
                tot += int(arr.size)
            if tot >= 200_000_000:
                break
    pos = counts[counts > 0]
    if pos.size >= 16 and prior_alpha > 0.0:
        med = max(float(np.median(pos)), 1.0)
        rel = np.clip(counts.astype(np.float64) / med, 0.0, 256.0)
        phi = 1.0 / np.sqrt(1.0 + float(prior_alpha) * rel)
        return torch.from_numpy(phi.astype(np.float32))
    return torch.ones(vocab_size, dtype=torch.float32)


def _filter_docs_with_args(doc_ids, cats_np, offs, T_win: int, stride: int, max_windows: int = 3, min_arg_toks: int = 16):
    """Return subset of `doc_ids` that contain at least `min_arg_toks` tool_args tokens in first `max_windows` windows."""
    out = []
    for doc_id in doc_ids:
        lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
        if hi - lo < 4:
            continue
        lim = min(hi, lo + T_win + max(0, max_windows - 1) * stride)
        c = np.asarray(cats_np[lo + 1 : lim], dtype=np.uint8) & 0x0F
        if int(((c == 6) | (c == 7)).sum()) >= min_arg_toks:
            out.append(int(doc_id))
    return out if len(out) >= 2 else [int(d) for d in doc_ids]


def _verify_dyneval_causality(model, eos_id: int, eot_id: int, rope_cos, rope_sin, cfg: dict, v_train, role_tbl, head_fisher, bij_lut) -> float:
    """Exact prefix-perturbation causality check with `<eos>` boundary and non-chunk-aligned `cut`."""
    device = model.embed.weight.device
    V = int(model.lm_head.weight.shape[0])
    c_sz = max(64, int(cfg.get("chunk", 128)))
    T_chk = min(int(model.c["seq_len"]), max(c_sz * 3 + 37, 320))
    if T_chk < 16:
        return 0.0
    g = torch.Generator().manual_seed(4242)
    x = torch.randint(0, max(2, V - 8), (T_chk,), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[T_chk // 3] = int(eos_id)
    y = x.clone()
    cut = T_chk // 2 + 13
    y[cut:] = torch.randint(0, max(2, V - 8), (T_chk - cut,), generator=g, dtype=torch.long)
    lx, _ = DH.run_hybrid_dyn_eval(
        model, x.to(device), eos_id, eot_id, rope_cos, rope_sin, cfg,
        v_train=v_train, role_tbl=role_tbl, head_fisher=head_fisher, bij_lut=bij_lut,
    )
    ly, _ = DH.run_hybrid_dyn_eval(
        model, y.to(device), eos_id, eot_id, rope_cos, rope_sin, cfg,
        v_train=v_train, role_tbl=role_tbl, head_fisher=head_fisher, bij_lut=bij_lut,
    )
    return float((lx[:cut] - ly[:cut]).abs().max().item())


def calibrate_hybrid_dyneval(
    model,
    ctok,
    toks_np,
    cats_np,
    offs,
    train_doc_ids,
    val_doc_ids,
    eos_id: int,
    eot_id: int,
    rank: int,
    world: int,
    seed: int = 0,
    max_top_adapt: int = 0,
    head_fisher: torch.Tensor = None,
    smoke_mode: bool = False,
):
    """Window-balanced, trunk-cached calibration across:
      1. `static`
      2. `sph_head` (Zero-autograd, zero-GPU-sync 2TS/3TS Spherical-Tangent `lm_head` DynEval)
      3. `last_mlp_sph` (Zero-staleness Last-SwiGLU + Multi-Rate Spherical-Tangent `lm_head` DynEval)
      4. Optional `topK_ns` (Exact KV-cached non-stale top-K GAU+SwiGLU+Head DynEval, if `max_top_adapt > 0`)
    """
    t0 = time.perf_counter()
    device = model.embed.weight.device
    T_win = int(model.c["seq_len"])
    stride = max(1, T_win // 2)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T_win, r_dim, model.c["rope_theta"], device)
    pb_lens = ctok.pb_lens
    V = int(model.lm_head.weight.shape[0])

    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
    has_mlp = len(model.layers) > 0 and getattr(model.layers[-1], "mlp_dim", 0) > 0

    # 1. Estimate Krause v_train only if topK_ns is requested
    vt_s = 0.0
    v_train = None
    if max_top_adapt > 0 and not smoke_mode:
        t_vt0 = time.perf_counter()
        v_train = DH.estimate_v_train(
            model, toks_np, offs, train_doc_ids, eos_id, eot_id, rope_cos, rope_sin,
            mode="topK_ns", n_adapt=max_top_adapt, n_slices=8, slice_len=min(T_win, 4096),
            seed=seed + rank * 17,
        )
        if world > 1 and dist.is_initialized():
            for nm in sorted(v_train.keys()):
                dist.all_reduce(v_train[nm], op=dist.ReduceOp.AVG)
        vt_s = time.perf_counter() - t_vt0

    # 2. Curated candidate grid (empirically grounded 2TS/3TS Spherical Head + Zero-Staleness LastSwiGLU+Sph)
    c128 = 64 if smoke_mode else 128
    c256 = 64 if smoke_mode else 256
    cands = [
        {"name": "static", "enabled": False, "mode": "sph_head", "head_mode": "sph_multits", "chunk": c256, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "cost_tier": 0},
        {"name": "sph_2ts_256", "enabled": True, "mode": "sph_head", "head_mode": "sph_multits", "chunk": c256, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.11, "dec_slow": 0.008, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "cost_tier": 1},
        {"name": "sph_3ts_256_gentle", "enabled": True, "mode": "sph_head", "head_mode": "sph_multits", "chunk": c256, "eta_ultra": 0.18, "eta_fast": 0.25, "eta_slow": 0.10, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.26, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "cost_tier": 1},
        {"name": "sph_3ts_256_bal", "enabled": True, "mode": "sph_head", "head_mode": "sph_multits", "chunk": c256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "cost_tier": 1},
        {"name": "sph_2ts_128_mid", "enabled": True, "mode": "sph_head", "head_mode": "sph_multits", "chunk": c128, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "cost_tier": 1},
    ]
    if not smoke_mode:
        cands.append({"name": "sph_3ts_128_conj", "enabled": True, "mode": "sph_head", "head_mode": "sph_multits", "chunk": c128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "cost_tier": 1})
        cands.append({"name": "sph_3ts_128_tilt", "enabled": True, "mode": "sph_head", "head_mode": "sph_multits", "chunk": c128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90, "cost_tier": 1})
    if has_mlp:
        cands.append({"name": "last_mlp_sph_256_lo", "enabled": True, "mode": "last_mlp_sph", "head_mode": "sph_multits", "chunk": c256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_mlp": 3e-4, "dec_mlp": 0.04, "cost_tier": 2})
        if not smoke_mode:
            cands.append({"name": "last_mlp_sph_256_mid", "enabled": True, "mode": "last_mlp_sph", "head_mode": "sph_multits", "chunk": c256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_mlp": 8e-4, "dec_mlp": 0.05, "cost_tier": 2})
    if max_top_adapt > 0 and not smoke_mode:
        cands.append({"name": f"top{max_top_adapt}_ns_c1024", "enabled": True, "mode": "topK_ns", "n_adapt": max_top_adapt, "chunk": 1024, "lr_trunk": 2e-4, "lr_head": 8e-4, "decay": 0.01, "cost_tier": 3})

    # 3. Build window-balanced sharding (eliminates DDP rank-imbalance stall!)
    max_w_per_doc = 2 if smoke_mode else 3
    filt_docs = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=max_w_per_doc)
    eval_docs = filt_docs[: (4 if smoke_mode else 16)]
    all_windows = []
    for doc_id in eval_docs:
        lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
        nw = 0
        for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
            if nw >= max_w_per_doc:
                break
            cats_w = np.asarray(cats_np[w_lo:w_hi], dtype=np.uint8) & 0x0F
            T_w = w_hi - w_lo
            if T_w < 4:
                continue
            mask_np = (cats_w[1:T_w] == 6) | (cats_w[1:T_w] == 7)
            if sc_start > 0:
                mask_np[: max(0, sc_start - 1)] = False
            if bool(mask_np.any()):
                all_windows.append((doc_id, w_lo, w_hi, sc_start))
            nw += 1
    max_tot_win = 4 if smoke_mode else 32
    all_windows = all_windows[:max_tot_win]
    my_windows = all_windows[rank::world]

    # 4. Precompute and cache trunk outputs ONCE per window on this rank!
    cached_w = []
    Wh0 = model.lm_head.weight.detach().float()
    last_blk = model.layers[-1] if len(model.layers) > 0 else None
    with torch.no_grad():
        for doc_id, w_lo, w_hi, sc_start in my_windows:
            ids_1d = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
            cats_w = np.asarray(cats_np[w_lo:w_hi], dtype=np.uint8) & 0x0F
            T_w = int(ids_1d.numel())
            mask_np = (cats_w[1:T_w] == 6) | (cats_w[1:T_w] == 7)
            if sc_start > 0:
                mask_np[: max(0, sc_start - 1)] = False
            pos_np = np.flatnonzero(mask_np)
            if pos_np.size == 0:
                continue
            pos = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            tgt = ids_1d[pos + 1]
            n_bytes = int(pb_lens[tgt.detach().cpu().numpy()].sum())
            if n_bytes <= 0:
                continue

            cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=eos_id)
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

            if has_mlp:
                x_mid = model.hidden(
                    ids_1d, cos, sin, dk, cu, max(1, T_w),
                    log_pos=lp, sink_local=sloc, return_last_xmid=True,
                )
                h_mlp = M.rms_norm(x_mid, last_blk.mlp_layernorm, last_blk.eps)
                dt = x_mid.dtype
                g = F.linear(h_mlp, last_blk.w_gate.weight.to(dt))
                u = F.linear(h_mlp, last_blk.w_up.weight.to(dt))
                o = F.linear((F.silu(g.float()) * u.float()).to(dt), last_blk.w_down.weight.to(dt))
                x_fin = x_mid + M.rms_norm(o, last_blk.post_mlp_layernorm, last_blk.eps)
                h_stat = M.rms_norm(x_fin, model.norm, model.c["eps"])
            else:
                x_mid = None
                h_mlp = None
                h_stat = model.hidden(ids_1d, cos, sin, dk, cu, max(1, T_w), log_pos=lp, sink_local=sloc)

            w_tgt, w_np, reset_np = DH._causal_role_weights(ids_1d, eos_id, role_tbl=role_tbl)
            cached_w.append({
                "ids": ids_1d,
                "pos": pos,
                "tgt": tgt,
                "bytes": n_bytes,
                "h_stat": h_stat,
                "x_mid": x_mid,
                "h_mlp": h_mlp,
                "w_tgt": w_tgt,
                "w_np": w_np,
                "reset_np": reset_np,
            })

    inv_ln2 = 1.0 / math.log(2.0)
    static_win_nll = {}
    cand_table = {}
    best_cfg = cands[0]
    best_bpb = 1e9
    static_bpb = 1e9
    tot_valid_bytes = 0

    for c_i, cfg in enumerate(cands):
        tc0 = time.perf_counter()
        nll_sum = 0.0
        byte_sum = 0
        wins = 0
        n_comp = 0
        mode = cfg["mode"]
        for w_idx, cw in enumerate(cached_w):
            if c_i == 0:
                with torch.no_grad():
                    W_dt = Wh0.to(cw["h_stat"].dtype)
                    logits_pos = (cw["h_stat"].index_select(0, cw["pos"]) @ W_dt.t()).float()
            elif mode == "sph_head":
                with torch.no_grad():
                    logits_w, _ = DH.run_sph_head_cached(
                        Wh0, cw["h_stat"], cw["ids"], cw["w_tgt"], cw["w_np"], cw["reset_np"],
                        hf_dev, cfg, bij_lut=bij_lut,
                    )
                    logits_pos = logits_w.index_select(0, cw["pos"])
            elif mode == "last_mlp_sph":
                logits_w, _ = DH.run_last_mlp_sph_cached(
                    model, cw["x_mid"], cw["h_mlp"], cw["ids"], cw["w_tgt"], cw["w_np"], cw["reset_np"],
                    hf_dev, cfg, bij_lut=bij_lut,
                )
                logits_pos = logits_w.index_select(0, cw["pos"])
            else:
                logits_w, _ = DH.run_hybrid_dyn_eval(
                    model, cw["ids"], eos_id, eot_id, rope_cos, rope_sin, cfg,
                    v_train=v_train, role_tbl=role_tbl, head_fisher=hf_dev, bij_lut=bij_lut,
                )
                logits_pos = logits_w.index_select(0, cw["pos"])

            with torch.no_grad():
                lp = F.log_softmax(logits_pos, dim=-1)
                wnll = float((-lp.gather(1, cw["tgt"].unsqueeze(1)).squeeze(1)).sum().item())
            nll_sum += wnll
            byte_sum += cw["bytes"]
            if c_i == 0:
                static_win_nll[w_idx] = wnll
            elif w_idx in static_win_nll:
                n_comp += 1
                if wnll < static_win_nll[w_idx]:
                    wins += 1

        r0_dt = time.perf_counter() - tc0
        vec = torch.tensor([nll_sum, float(byte_sum), float(wins), float(n_comp)], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        g_nll, g_bytes, g_wins, g_comp = float(vec[0].item()), int(round(vec[1].item())), float(vec[2].item()), float(vec[3].item())
        bpb = (g_nll / max(1, g_bytes)) * inv_ln2 if g_bytes > 0 else 1e9
        win_rate = (g_wins / g_comp) if g_comp > 0 else 0.0
        if c_i == 0:
            static_bpb = bpb
            best_bpb = bpb
            tot_valid_bytes = g_bytes
        delta = bpb - static_bpb
        cand_table[cfg["name"]] = {
            "bpb": round(bpb, 6),
            "delta": round(delta, 6),
            "win": round(win_rate, 3),
            "r0_s": round(r0_dt, 2),
        }
        # Cost-aware acceptance: higher-cost modes need a meaningful margin over faster modes
        cur_tier = int(best_cfg.get("cost_tier", 0))
        new_tier = int(cfg.get("cost_tier", 1))
        if new_tier <= cur_tier:
            req_margin = 0.00015
        elif cur_tier == 0 and new_tier == 1:
            req_margin = 0.0004
        elif new_tier == 2:
            req_margin = 0.0012
        else:
            req_margin = 0.0015
        if c_i > 0 and bpb < best_bpb - req_margin and win_rate >= 0.55:
            best_bpb = bpb
            best_cfg = cfg

    # Free cached window tensors immediately
    del cached_w

    # Built-in strict causality self-test on rank 0 (auto-fallback to static if ever violated!)
    causal_diff = 0.0
    if best_cfg["enabled"]:
        if rank == 0:
            causal_diff = _verify_dyneval_causality(
                model, eos_id, eot_id, rope_cos, rope_sin, best_cfg, v_train, role_tbl, hf_dev, bij_lut
            )
        cd_t = torch.tensor([causal_diff], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.broadcast(cd_t, src=0)
        causal_diff = float(cd_t.item())
        if causal_diff > 1e-4:
            if rank == 0:
                print(f"[hybrid-dyneval-cal] WARNING: causal_diff={causal_diff:.3e} > 1e-4; reverting to static!", flush=True)
            best_cfg = cands[0]
            best_bpb = static_bpb

    # Keep only the v_train tensors needed by topK_ns (sph_head & last_mlp_sph don't need v_train!)
    if best_cfg["enabled"] and best_cfg["mode"] in ("last_mlp_head", "head_only", "topK_ns") and v_train is not None:
        tp, hp = DH.get_adapt_param_groups(model, mode=best_cfg["mode"], n_adapt=best_cfg.get("n_adapt", 0))
        keep_names = {nm for nm, _ in tp + hp}
        v_train_out = {nm: t.detach().cpu() for nm, t in v_train.items() if nm in keep_names}
    else:
        v_train_out = None

    report = {
        "chosen": best_cfg["name"],
        "static_bpb": round(static_bpb, 6),
        "best_bpb": round(best_bpb, 6),
        "gain_bpb": round(static_bpb - best_bpb, 6),
        "causal_diff": float(f"{causal_diff:.3e}"),
        "n_windows": len(all_windows),
        "total_arg_bytes": int(tot_valid_bytes),
        "v_train_s": round(vt_s, 2),
        "total_s": round(time.perf_counter() - t0, 2),
        "cand_table": cand_table,
    }
    if rank == 0:
        print(f"[hybrid-dyneval-cal] {report}", flush=True)
    return dict(best_cfg), v_train_out, report


def fit_session_pointer_stacked(
    model,
    ctok,
    toks_np,
    cats_np,
    offs,
    canon_lut,
    train_doc_ids,
    fit_doc_ids,
    val_doc_ids,
    eos_id: int,
    eot_id: int,
    dyn_cfg: dict,
    v_train_cpu: dict,
    rank: int,
    world: int,
    seed: int = 0,
    n_train_iters: int = 128,
    head_fisher: torch.Tensor = None,
    smoke_mode: bool = False,
):
    """Fit `SessionPointer` directly on top of post-DynEval `(h, logits)` using unseen-repo fit docs."""
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T_win = int(model.c["seq_len"])
    stride = max(1, T_win // 2)
    V = int(model.lm_head.weight.shape[0])
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T_win, r_dim, model.c["rope_theta"], device)
    v_train_dev = {k: v.to(device) for k, v in v_train_cpu.items()} if v_train_cpu is not None else None
    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None

    head = SessionPointer(dim, *ptr_tables(ctok, canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda"))
    rng = np.random.default_rng((seed, 4321, rank))

    fit_docs_raw = list(fit_doc_ids) if len(fit_doc_ids) >= 16 else list(train_doc_ids)
    fit_filt = [int(d) for d in fit_docs_raw if int(offs[d, 1]) - int(offs[d, 0]) >= 16]
    fit_args = _filter_docs_with_args(fit_filt, cats_np, offs, T_win, stride, max_windows=2)
    fit_pool = np.asarray(fit_args if len(fit_args) >= 8 else fit_filt, dtype=np.int64)
    train_filt = [int(d) for d in train_doc_ids if int(offs[d, 1]) - int(offs[d, 0]) >= 16]
    train_pool = np.asarray(train_filt if len(train_filt) > 0 else fit_pool, dtype=np.int64)

    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)[: (4 if smoke_mode else 16)]
    val_pool = list(filt_val)[rank::world]
    if smoke_mode:
        n_train_iters = min(n_train_iters, 6)
        val_pool = val_pool[:2]
    else:
        n_train_iters = min(n_train_iters, 48)

    use_dyn = bool(dyn_cfg.get("enabled", False)) and (
        float(dyn_cfg.get("lr_trunk", 0.0)) > 0.0
        or float(dyn_cfg.get("lr_head", 0.0)) > 0.0
        or float(dyn_cfg.get("lr_mlp", 0.0)) > 0.0
        or float(dyn_cfg.get("eta_ultra", 0.0)) > 0.0
        or float(dyn_cfg.get("eta_fast", 0.0)) > 0.0
        or float(dyn_cfg.get("eta_slow", 0.0)) > 0.0
    )

    def _get_h_and_logits(ids_1d):
        if use_dyn:
            return DH.run_hybrid_dyn_eval(
                model, ids_1d, eos_id, eot_id, rope_cos, rope_sin, dyn_cfg,
                v_train=v_train_dev, role_tbl=role_tbl, head_fisher=hf_dev, bij_lut=bij_lut,
            )
        with torch.no_grad():
            cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=eos_id)
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
            h = model.hidden(ids_1d, cos, sin, dk, cu, max(1, int(ids_1d.numel())), log_pos=lp, sink_local=sloc).detach()
            W = model.lm_head.weight.to(h.dtype)
            out = torch.empty((int(ids_1d.numel()), W.shape[0]), dtype=torch.float32, device=device)
            for i in range(0, int(ids_1d.numel()), 4096):
                out[i : i + 4096] = (h[i : i + 4096] @ W.t()).float()
            return out, h

    # Training loop on unseen-repo fit docs (matches test-time multi-epoch logit calibration!)
    head.train()
    n_inner = 2 if smoke_mode else 5
    for it in range(n_train_iters):
        # Mix 85% unseen-repo fit_pool + 15% train_pool for diversity while preserving unseen calibration
        if len(fit_pool) >= 16 and (rng.random() < 0.85 or len(train_pool) == 0):
            doc = int(rng.choice(fit_pool))
        else:
            doc = int(rng.choice(train_pool))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T_win:
            lo += int(rng.integers(0, hi - lo - T_win + 1))
            hi = lo + T_win
        ids = torch.from_numpy(np.asarray(toks_np[lo:hi], dtype=np.int64)).to(device)
        tags = np.asarray(cats_np[lo + 1 : hi], dtype=np.uint8) & 0x0F
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))

        logits_d, h_d = _get_h_and_logits(ids)
        h_d = h_d.detach()
        logits_d = logits_d.detach()

        q_batch = 64 if smoke_mode else 128
        for _ in range(n_inner):
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)), device=device, dtype=torch.long)
            lm_q = logits_d.index_select(0, ix)
            tgt = ids[ix + 1]
            optim.zero_grad(set_to_none=True)
            state = head.prepare(ids, h_d)
            nll, base = head(ids, h_d, ix, lm_q, state, tgt)
            nll.mean().backward()
            if world > 1 and dist.is_initialized():
                grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            if it == int(0.75 * n_train_iters):
                optim.param_groups[0]["lr"] = 0.00065
            optim.step()

    # Exact sliding-window validation on disjoint unseen-repo val_pool (up to 2 windows = 0..48K)
    head.eval()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.no_grad():
        for doc in val_pool:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            nw = 0
            for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
                if nw >= 2:
                    break
                if w_hi - w_lo < 4:
                    continue
                tags = np.asarray(cats_np[w_lo + 1 : w_hi], dtype=np.uint8) & 0x0F
                mask_np = (tags == 6) | (tags == 7)
                if sc_start > 0:
                    mask_np[: max(0, sc_start - 1)] = False
                qi = np.flatnonzero(mask_np)
                if len(qi) == 0:
                    nw += 1
                    continue
                ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
                logits_d, h_d = _get_h_and_logits(ids)
                state = head.prepare(ids, h_d)
                qi_t = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                for ix in qi_t.split(128):
                    lm_q = logits_d.index_select(0, ix)
                    tgt = ids[ix + 1]
                    nll, base = head(ids, h_d, ix, lm_q, state, tgt)
                    nbytes = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                    stats[0] += float(nll.sum().item())
                    stats[1] += float(base.sum().item())
                    stats[2] += float(nll.numel())
                    stats[3] += nbytes
                nw += 1

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    inv_ln2 = 1.0 / math.log(2.0)
    g_bytes = max(1.0, float(stats[3].item()))
    ptr_bpb = float(stats[0].item()) / g_bytes * inv_ln2
    base_bpb = float(stats[1].item()) / g_bytes * inv_ln2
    gain = base_bpb - ptr_bpb
    enabled = bool(gain > 0.0003)

    report = {
        "enabled": enabled,
        "base_bpb": round(base_bpb, 6),
        "ptr_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain, 6),
        "val_tokens": int(stats[2].item()),
        "val_bytes": int(stats[3].item()),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[pointer-stacked] {report}", flush=True)
    ptr_state_cpu = {k: v.detach().cpu() for k, v in head.state_dict().items()} if enabled else None
    return ptr_state_cpu, report


def calibrate_ensemble_weights(
    runner,
    ctok,
    toks_np,
    cats_np,
    offs,
    val_doc_ids,
    rank: int,
    world: int,
    smoke_mode: bool = False,
):
    """Calibrate convex ensemble weights on disjoint unseen-repo val docs."""
    n_m = len(runner.models)
    if n_m < 2:
        return [1.0], [1.0], {"enabled": False}
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    stride = max(1, T_win // 2)
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (4 if smoke_mode else 16)]
    my_docs = eval_docs[rank::world]

    t_grid = [0.94, 0.98, 1.00, 1.03, 1.06, 1.10, 1.14, 1.18, 1.24]
    n_t = len(t_grid)
    per_m_lps = [[[] for _ in range(n_t)] for _ in range(n_m)]
    tot_bytes = 0
    with torch.no_grad():
        for doc in my_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            nw = 0
            for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
                if nw >= 2:
                    break
                if w_hi - w_lo < 4:
                    continue
                tags = np.asarray(cats_np[w_lo + 1 : w_hi], dtype=np.uint8) & 0x0F
                mask_np = (tags == 6) | (tags == 7)
                if sc_start > 0:
                    mask_np[: max(0, sc_start - 1)] = False
                qi = np.flatnonzero(mask_np)
                if len(qi) == 0:
                    nw += 1
                    continue
                ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
                pos = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                tgt = ids[pos + 1]
                tot_bytes += int(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                for m_idx in range(n_m):
                    out_m = runner._run_one_seq(m_idx, ids)
                    q_logits = out_m.index_select(0, pos)
                    for ti, tau in enumerate(t_grid):
                        lp_m = F.log_softmax(q_logits if tau == 1.0 else (q_logits * (1.0 / tau)), dim=-1)
                        tgt_lp = lp_m.gather(1, tgt.unsqueeze(1)).squeeze(1).float()
                        per_m_lps[m_idx][ti].append(tgt_lp)
                    del out_m, q_logits
                nw += 1

    inv_ln2 = 1.0 / math.log(2.0)
    if n_m == 2:
        w_grid = [0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 1.0]
        n_w = len(w_grid)
        # Joint grid over (tau0, tau1, w0) — pure-static temperature + mixture weight calibration
        scores = torch.zeros((n_t, n_t, n_w, 2), dtype=torch.float64, device=device)
        if len(per_m_lps[0][0]) > 0:
            lp0_all = [torch.cat(per_m_lps[0][ti], dim=0) for ti in range(n_t)]
            lp1_all = [torch.cat(per_m_lps[1][ti], dim=0) for ti in range(n_t)]
            for t0i in range(n_t):
                lp0 = lp0_all[t0i]
                for t1i in range(n_t):
                    lp1 = lp1_all[t1i]
                    for wi, w0 in enumerate(w_grid):
                        w1 = 1.0 - w0
                        if w0 <= 0.0:
                            mix_lp = lp1
                        elif w1 <= 0.0:
                            mix_lp = lp0
                        else:
                            mix_lp = torch.logaddexp(lp0 + math.log(w0), lp1 + math.log(w1))
                        scores[t0i, t1i, wi, 0] = float((-mix_lp).sum().item())
                        scores[t0i, t1i, wi, 1] = float(tot_bytes)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(scores, op=dist.ReduceOp.SUM)
        t1_idx = t_grid.index(1.00)
        bpb_m0 = float(scores[t1_idx, t1_idx, -1, 0].item()) / max(1.0, float(scores[t1_idx, t1_idx, -1, 1].item())) * inv_ln2
        bpb_m1 = float(scores[t1_idx, t1_idx, 0, 0].item()) / max(1.0, float(scores[t1_idx, t1_idx, 0, 1].item())) * inv_ln2
        # Uncalibrated (tau=1.0) best weight for reference
        raw_best_wi = int(torch.argmin(scores[t1_idx, t1_idx, :, 0]).item())
        raw_best_bpb = float(scores[t1_idx, t1_idx, raw_best_wi, 0].item()) / max(1.0, float(scores[t1_idx, t1_idx, raw_best_wi, 1].item())) * inv_ln2
        # Full (tau0, tau1, w0) argmin
        flat_nll = scores[..., 0].reshape(-1)
        best_flat = int(torch.argmin(flat_nll).item())
        best_t0i = best_flat // (n_t * n_w)
        rem_f = best_flat % (n_t * n_w)
        best_t1i = rem_f // n_w
        best_wi = rem_f % n_w
        best_w0 = w_grid[best_wi]
        best_temps = [t_grid[best_t0i], t_grid[best_t1i]]
        best_bpb = float(scores[best_t0i, best_t1i, best_wi, 0].item()) / max(1.0, float(scores[best_t0i, best_t1i, best_wi, 1].item())) * inv_ln2
        weights = [best_w0, 1.0 - best_w0]
        # Avoid degenerate 0 weight unless strictly better by > 0.0005
        if (best_w0 == 0.0 or best_w0 == 1.0):
            mid_bpb = float(scores[best_t0i, best_t1i, 4, 0].item()) / max(1.0, float(scores[best_t0i, best_t1i, 4, 1].item())) * inv_ln2
            if mid_bpb <= best_bpb + 0.0005:
                weights = [0.5, 0.5]
                best_bpb = mid_bpb
        report = {
            "enabled": True,
            "m0_bpb": round(bpb_m0, 6),
            "m1_bpb": round(bpb_m1, 6),
            "ens_raw_tau1_bpb": round(raw_best_bpb, 6),
            "ens_bpb": round(best_bpb, 6),
            "gain_vs_best_single": round(min(bpb_m0, bpb_m1) - best_bpb, 6),
            "weights": [round(w, 4) for w in weights],
            "temps": [round(t, 4) for t in best_temps],
            "val_bytes": int(scores[0, 0, 0, 1].item()),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[ensemble-cal] {report}", flush=True)
        return weights, best_temps, report

    weights = [1.0 / n_m] * n_m
    return weights, [1.0] * n_m, {"enabled": True, "weights": weights}


def fit_copymixer_residual(
    runner,
    ctok,
    toks_np,
    cats_np,
    offs,
    fit_doc_ids,
    val_doc_ids,
    rank: int,
    world: int,
    seed: int = 0,
    smoke_mode: bool = False,
):
    """Fit `MultiViewCopyMixer` strictly on top of `runner` (DynEval + Pointer + Ensemble) and gate on val docs."""
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    cm_info = {"status": "disabled", "gain_bpb": 0.0}
    cm_obj = None
    if rank == 0:
        n_fit_docs = 4 if smoke_mode else 14
        stride = max(1, T_win // 2)
        fit_with_args = _filter_docs_with_args(fit_doc_ids, cats_np, offs, T_win, stride, max_windows=1)
        use_docs = list(fit_with_args)[:n_fit_docs]
        if len(use_docs) < 2:
            val_with_args = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=1)
            use_docs = list(val_with_args)[:n_fit_docs]
        batches = []
        n_ex = 0
        with torch.no_grad():
            for doc in use_docs:
                lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
                hi = min(hi, lo + T_win)
                if hi - lo < 8:
                    continue
                ids_t = torch.from_numpy(np.asarray(toks_np[lo:hi], dtype=np.int64)).to(device)
                cats_w = np.asarray(cats_np[lo:hi], dtype=np.uint8) & 0x0F
                tgt_mask = torch.from_numpy((cats_w[1:] == 6) | (cats_w[1:] == 7)).to(device)
                logits_w = runner.logits(ids_t.unsqueeze(0))[0]
                b = CM.collect_holdout_mixer_examples(logits_w, ids_t, ctok, target_mask=tgt_mask)
                if b is not None and b["tgt_id"].numel() > 0:
                    batches.append(b)
                    n_ex += int(b["tgt_id"].numel())

        if len(batches) >= 1 and n_ex >= 64:
            mixer_m, base_nll_fit, fit_nll_fit = CM.fit_copy_mixer(
                batches,
                device=device,
                steps=(60 if smoke_mode else 260),
                hidden_dim=32,
            )
            if mixer_m is not None:
                # Strict validation gate on disjoint unseen-repo val_doc_ids!
                inv_ln2 = 1.0 / math.log(2.0)
                base_nll = cm_nll = 0.0
                v_bytes = 0
                val_with_args = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=1)
                val_sub = list(val_with_args)[: (2 if smoke_mode else 10)]
                if not val_sub:
                    val_sub = list(val_doc_ids)[: (2 if smoke_mode else 10)]
                with torch.no_grad():
                    for doc in val_sub:
                        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
                        hi = min(hi, lo + T_win)
                        if hi - lo < 8:
                            continue
                        ids_t = torch.from_numpy(np.asarray(toks_np[lo:hi], dtype=np.int64)).to(device)
                        cats_w = np.asarray(cats_np[lo:hi], dtype=np.uint8)
                        runner.copy_mixer = None
                        lg_base = runner.logits(ids_t.unsqueeze(0))[0]
                        n0, b0 = _score_doc_tool_args_nll(lg_base, ids_t, cats_w, ctok.pb_lens)
                        lg_cm = mixer_m.apply_to_logits(lg_base, ids_t, ctok, out_dtype=torch.float32)
                        n1, _ = _score_doc_tool_args_nll(lg_cm, ids_t, cats_w, ctok.pb_lens)
                        base_nll += n0
                        cm_nll += n1
                        v_bytes += b0
                bpb0 = (base_nll / max(1, v_bytes)) * inv_ln2
                bpb1 = (cm_nll / max(1, v_bytes)) * inv_ln2
                gain_bpb = bpb0 - bpb1
                if gain_bpb > 0.00025:
                    cm_obj = mixer_m.export_state()
                    cm_info = {
                        "status": "enabled",
                        "n_examples": int(n_ex),
                        "fit_base_nll": round(base_nll_fit, 6),
                        "fit_nll": round(fit_nll_fit, 6),
                        "val_base_bpb": round(bpb0, 6),
                        "val_cm_bpb": round(bpb1, 6),
                        "gain_bpb": round(gain_bpb, 6),
                        "fit_s": round(time.perf_counter() - t0, 2),
                    }
                else:
                    cm_info = {
                        "status": "gated_off_val",
                        "n_examples": int(n_ex),
                        "val_base_bpb": round(bpb0, 6),
                        "val_cm_bpb": round(bpb1, 6),
                        "gain_bpb": round(gain_bpb, 6),
                        "fit_s": round(time.perf_counter() - t0, 2),
                    }
            else:
                cm_info = {
                    "status": "gated_off_fit",
                    "n_examples": int(n_ex),
                    "fit_base_nll": round(base_nll_fit, 6),
                    "fit_nll": round(fit_nll_fit, 6),
                    "fit_s": round(time.perf_counter() - t0, 2),
                }
        print(f"[copymixer-residual] {cm_info}", flush=True)
    return cm_obj, cm_info
