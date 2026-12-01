"""8-GPU Distributed Post-Training Calibration & Auto-Gating for Exp03:
  1. Window-balanced 8-GPU holdout sharding (`all_windows[rank::world]`, sorted by length desc)
  2. Final vs Tail-SWA paired holdout evaluation
  3. Stage-1 Slow `UpperDynEval` (`upper_mlp_only` / `upper_all_only` / `upper_mlp_head`) with SM90 Triton prefix caching
  4. Stage-2 Fast `3TS Spherical Head DynEval` (`dyn_logits_from_h_static`) calibrated ON TOP OF `(UpperDynEval + SessionPointer)` using cached `h_r`
  5. Multi-Model Probability-Space vs Logit-Space Mixer Calibration (`calibrate_ensemble_mixer`) on 80/20 doc split
  6. Unified `RenderCopy` (`rendercopy.Bonus`) calibrated ON TOP OF single `_M` or `_EnsembleM`

All calibration runs strictly on unseen-repo `/data/train` holdout sessions (never held-out eval data),
with a strict 80/20 tune/validate split (`d % 5 != 0` vs `d % 5 == 0`) and causality verification.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import dyneval_upper as DU
import rendercopy as R
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def _extract_holdout_windows(ctok, holdout_texts, seq_len, rank, world, smoke_mode=False):
    """Pre-tokenize & build exact 32K half-stride tool_args scoring windows, balanced across ranks.

    Returns (local_windows, global_doc_bytes_np).
    NOTE: global_doc_bytes_np already covers ALL docs on every rank — do NOT all_reduce it!
    """
    n_docs = len(holdout_texts)
    doc_bytes = np.zeros(n_docs, dtype=np.float64)
    all_windows = []
    stride = max(1, seq_len // 2)
    for d in range(n_docs):
        txt = holdout_texts[d]
        if not txt:
            continue
        if smoke_mode and len(txt) > max(32768, seq_len * 20):
            txt = txt[: max(32768, seq_len * 20)]
        ids = ctok.encode(txt)
        if len(ids) < 8:
            continue
        offs = ctok.token_offsets(txt)
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        a_bytes = span_bytes(txt, spans)
        if a_bytes <= 0 or not offs:
            continue
        mask = model_output_mask(txt, np.asarray(offs, dtype=np.int64), spans)
        doc_bytes[d] = float(a_bytes)
        prev = 0
        n_tok = len(ids)
        for lo in range(0, n_tok, stride):
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            idx = np.nonzero(mask[lo + sf : hi])[0] + (sf - 1)
            prev = hi
            if len(idx):
                all_windows.append((d, ids[lo:hi], idx.astype(np.int64)))
            if hi == n_tok:
                break
    # Sort descending by window length and deal round-robin so every GPU rank finishes together
    all_windows.sort(key=lambda w: len(w[1]), reverse=True)
    local_windows = all_windows[rank::world]
    return local_windows, doc_bytes


def eval_holdout_bpb(
    model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
    pointer=None, upper_dyn_cfg=None, dyn_cfg=None, head_fisher=None,
    smoke_mode=False, precomputed=None, wrapper=None,
):
    """Compute exact tool_args BPB across holdout_texts (returns overall_bpb, val_bpb, total_bytes, doc_bits, doc_bytes)."""
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return 0.0, 0.0, 0.0, np.zeros(0), np.zeros(0)
    if precomputed is None:
        windows, doc_bytes_np = _extract_holdout_windows(ctok, holdout_texts, seq_len, rank, world, smoke_mode=smoke_mode)
    else:
        windows, doc_bytes_np = precomputed

    wrap = wrapper if wrapper is not None else M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, upper_dyn_cfg=upper_dyn_cfg, pointer=pointer,
    )
    ln2 = math.log(2.0)
    doc_bits = torch.zeros(n_docs, dtype=torch.float64, device=device)

    with torch.no_grad():
        for d, y, idx in windows:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = wrap.logits(y_t[None])[0]
            bits = 0.0
            for i in range(0, len(idx), 512):
                z = torch.as_tensor(idx[i : i + 512], dtype=torch.long, device=device)
                lg = logits.index_select(0, z)
                bits += float(F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()) / ln2
            doc_bits[d] += bits
            del logits

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)

    bits_np = doc_bits.cpu().numpy()
    bytes_np = doc_bytes_np
    tot_b = float(bytes_np.sum())
    overall_bpb = float(bits_np.sum() / tot_b) if tot_b > 0 else 0.0
    val_mask = np.asarray([(i % 5 == 0) and (bytes_np[i] > 0) for i in range(n_docs)], dtype=bool)
    val_b = float(bytes_np[val_mask].sum()) if val_mask.any() else 0.0
    val_bpb = float(bits_np[val_mask].sum() / val_b) if val_b > 0 else overall_bpb
    return overall_bpb, val_bpb, tot_b, bits_np, bytes_np


def verify_wrapper_causality(wrap, ctok, vocab_size: int, seq_len: int, test_chunk: int = 2048) -> float:
    """Strict-causality self-check for any `_M` or `_EnsembleM`: max abs diff must be <= 1e-4."""
    L_test = min(seq_len, max(test_chunk + 32, min(seq_len, 2 * test_chunk + 32)))
    if L_test <= 32:
        return 0.0
    gen = torch.Generator(device="cpu").manual_seed(1337)
    ids_a = torch.randint(16, max(32, vocab_size - 32), (1, L_test), generator=gen, dtype=torch.long)
    tc_en = ctok.token_to_id("<tool_call>")
    tc_ex = ctok.token_to_id("</tool_call>")
    cut = min(L_test - 8, max(16, test_chunk + 7))
    if tc_en is not None and tc_ex is not None and cut > 16:
        ids_a[0, max(2, cut - 15)] = tc_en
        ids_a[0, L_test - 4] = tc_ex
    ids_b = ids_a.clone()
    ids_b[0, cut + 1 :] = torch.randint(16, max(32, vocab_size - 32), (L_test - cut - 1,), generator=gen, dtype=torch.long)
    with torch.no_grad():
        la_full = wrap.logits(ids_a)[0].float()
        la_lp = F.log_softmax(la_full[: cut + 1], dim=-1)
        lb_lp = F.log_softmax(wrap.logits(ids_b)[0, : cut + 1].float(), dim=-1)
        d_pert = float((la_lp - lb_lp).abs().max().item())
        # Also test strict prefix truncation (short cut < chunk AND cut across chunks, matching nanotb.bpb.causal_check!)
        short_cut = min(96, cut)
        ls_lp = F.log_softmax(wrap.logits(ids_a[:, :short_cut])[0].float(), dim=-1)
        d_short = float((la_lp[:short_cut] - ls_lp).abs().max().item())
        lm_lp = F.log_softmax(wrap.logits(ids_a[:, : cut + 1])[0].float(), dim=-1)
        d_mid = float((la_lp - lm_lp).abs().max().item())
        diff = max(d_pert, d_short, d_mid)
    return diff


def verify_upper_dyn_causality(model, ctok, device, seq_len, upper_dyn_cfg, pointer=None, dyn_cfg=None, head_fisher=None) -> float:
    """Fast strict-causality self-check for Dual-Rate (UpperDynEval + 3TS-Head + SessionPointer)."""
    chunk = int((upper_dyn_cfg or {}).get("chunk", 2048)) if (upper_dyn_cfg and upper_dyn_cfg.get("enabled")) else int((dyn_cfg or {}).get("chunk", 128))
    wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, upper_dyn_cfg=upper_dyn_cfg, pointer=pointer,
    )
    return verify_wrapper_causality(wrap, ctok, int(model.c["vocab"]), seq_len, test_chunk=chunk)


def calibrate_upper_dyneval(
    model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
    pointer=None, smoke_mode=False, precomputed=None,
):
    """8-GPU parallel calibration of Stage-1 Slow Frozen-Lower / Full-Upper Chunked KV-Cached DynEval
    with SM90 Triton prefix caching across candidates sharing the same `adapt_start`.

    Includes `upper_mlp_only` & `upper_all_only` scopes (which keep `lm_head` pristine for Stage-2 3TS-Head)
    alongside `upper_mlp_head` as a direct baseline comparison.
    """
    t0 = time.perf_counter()
    static_cfg = {"name": "static", "enabled": False, "lr": 0.0}
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    if precomputed is None:
        precomputed = _extract_holdout_windows(ctok, holdout_texts, seq_len, rank, world, smoke_mode=smoke_mode)
    windows, doc_bytes_np = precomputed

    L = len(model.layers)
    s1 = max(L // 2, L - 1)
    has_final_mlp = L > 0 and model.layers[-1].mlp_dim > 0
    if smoke_mode:
        c_big = max(32, seq_len // 4)
        if has_final_mlp:
            candidates = [
                static_cfg,
                {"name": "final_swiglu_only_smoke", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": c_big, "lr": 0.010, "decay": 0.02, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
                {"name": "final_swiglu_head_smoke", "enabled": True, "scope": "final_swiglu_head", "adapt_start": s1, "chunk": c_big, "lr": 0.010, "decay": 0.02, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            ]
        else:
            candidates = [
                static_cfg,
                {"name": "upper_mlp_only_s1", "enabled": True, "scope": "upper_mlp_only", "adapt_start": s1, "chunk": c_big, "lr": 0.010, "decay": 0.02, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            ]
    else:
        # Zero-Attention-Recompute, Zero-KV-Staleness Final-SwiGLU DynEval (~5s on 8-GPU dev, 18x faster than top4!)
        # All attention layers 0..L-1 run ONCE via SM90 Triton+FA3; only final dense SwiGLU adapts (Stage-1),
        # leaving lm_head strictly for Stage-2 Per-Row Spherical 3TS (zero sparse-head sigma_W dilution!).
        # RMS-relative LR grid spans [2.5e-4 .. 4e-3] guided by H100 diagnostics (sr-43 #bd2bb04, sr-59 #3bed7bc).
        candidates = [
            static_cfg,
            {"name": "final_swiglu_c512_lr00012", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 512, "lr": 0.00012, "decay": 0.04, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c512_lr00025", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 512, "lr": 0.00025, "decay": 0.03, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c512_lr00050", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 512, "lr": 0.00050, "decay": 0.02, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c512_lr00100", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 512, "lr": 0.00100, "decay": 0.02, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c512_slowdec_lr00200", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 512, "lr": 0.00200, "decay": 0.01, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c256_lr00030", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 256, "lr": 0.00030, "decay": 0.02, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c256_slowdec_lr00080", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 256, "lr": 0.00080, "decay": 0.01, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c256_slowdec_lr00200", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 256, "lr": 0.00200, "decay": 0.01, "beta2": 0.9, "w_tool_call": 1.5, "grad_clip": 1.0},
            {"name": "final_swiglu_c512_broad_lr00100", "enabled": True, "scope": "final_swiglu_only", "adapt_start": s1, "chunk": 512, "lr": 0.00100, "decay": 0.015, "beta2": 0.9, "w_tool_call": 1.0, "w_tool_ident": 1.0, "w_tool_other": 1.0, "w_think_ident": 0.50, "grad_clip": 1.0},
        ]

    n_cand = len(candidates)
    all_bits = [None] * n_cand
    cand_times = [0.0] * n_cand
    ln2 = math.log(2.0)

    # 1. Evaluate static baseline (index 0)
    tc0 = time.perf_counter()
    _, _, _, bits0, _ = eval_holdout_bpb(
        model, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
        pointer=pointer, upper_dyn_cfg=static_cfg, smoke_mode=smoke_mode, precomputed=precomputed,
    )
    all_bits[0] = bits0
    cand_times[0] = round(time.perf_counter() - tc0, 2)

    # 2. Group enabled candidates by cache key so frozen trunk runs ONCE per group!
    base_wrap = M._M(model, ctok, device, seq_len, pointer=pointer)
    role_tbl = base_wrap._role_tbl
    by_group = {}
    for ci in range(1, n_cand):
        sc = str(candidates[ci].get("scope", "upper_mlp_only"))
        if sc in ("final_swiglu_only", "final_swiglu_head") and has_final_mlp:
            gkey = ("final_swiglu", s1)
        else:
            gkey = ("prefix", int(candidates[ci]["adapt_start"]))
        by_group.setdefault(gkey, []).append(ci)

    for (gmode, as_i), ci_list in by_group.items():
        prefix_caches = []
        with torch.no_grad():
            for d, y, idx in windows:
                y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                if gmode == "final_swiglu":
                    pc = DU.extract_final_mlp_cache(
                        model, y_t, base_wrap._rope, base_wrap.eos_id, base_wrap.eot_id
                    )
                else:
                    pc = DU.extract_prefix_cache(
                        model, y_t, base_wrap._rope, base_wrap.eos_id, base_wrap.eot_id, as_i
                    )
                prefix_caches.append((d, y, y_t, idx, pc))

        for ci in ci_list:
            c_cfg = candidates[ci]
            tc0 = time.perf_counter()
            doc_bits = torch.zeros(n_docs, dtype=torch.float64, device=device)
            with torch.no_grad():
                for d, y, y_t, idx, pc in prefix_caches:
                    out_r, h_r, h_mid_r = DU.chunked_upper_dyneval(
                        model, y_t, base_wrap._rope, role_tbl,
                        base_wrap.eos_id, base_wrap.eot_id, y,
                        chunk_size=int(c_cfg["chunk"]),
                        lr=float(c_cfg["lr"]),
                        decay=float(c_cfg.get("decay", 0.02)),
                        beta2=float(c_cfg.get("beta2", 0.9)),
                        adapt_start=as_i,
                        scope=str(c_cfg.get("scope", "upper_mlp_only")),
                        w_tool_call=float(c_cfg.get("w_tool_call", 1.5)),
                        w_tool_ident=float(c_cfg.get("w_tool_ident", 0.90)),
                        w_tool_other=float(c_cfg.get("w_tool_other", 0.45)),
                        w_think_ident=float(c_cfg.get("w_think_ident", 0.12)),
                        grad_clip=float(c_cfg.get("grad_clip", 1.0)),
                        prefix_cache=pc,
                        return_mid=True,
                    )
                    logits = base_wrap._apply_pointer_and_bonus(y_t, y, h_r, out_r, h_mid=h_mid_r)
                    bits = 0.0
                    for i in range(0, len(idx), 512):
                        z = torch.as_tensor(idx[i : i + 512], dtype=torch.long, device=device)
                        lg = logits.index_select(0, z)
                        bits += float(F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()) / ln2
                    doc_bits[d] += bits
                    del out_r, h_r, h_mid_r, logits
            if use_ddp:
                dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
            all_bits[ci] = doc_bits.cpu().numpy()
            cand_times[ci] = round(time.perf_counter() - tc0, 2)

        del prefix_caches
        if device.type == "cuda":
            torch.cuda.empty_cache()

    chosen = static_cfg
    info = {}
    if rank == 0:
        bytes_np = doc_bytes_np
        valid = bytes_np > 0
        fit_mask = np.asarray([(i % 5 != 0) and valid[i] for i in range(n_docs)], dtype=bool)
        val_mask = np.asarray([(i % 5 == 0) and valid[i] for i in range(n_docs)], dtype=bool)
        if not fit_mask.any():
            fit_mask = valid
        if not val_mask.any():
            val_mask = valid

        tot_b = float(bytes_np[valid].sum())
        fit_b = float(bytes_np[fit_mask].sum())
        val_b = float(bytes_np[val_mask].sum())

        if tot_b <= 0 or fit_b <= 0:
            info = {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}
        else:
            overall_scores = [float(b[valid].sum() / tot_b) for b in all_bits]
            fit_scores = [float(b[fit_mask].sum() / fit_b) for b in all_bits]
            val_scores = [float(b[val_mask].sum() / val_b) for b in all_bits]
            base_fit, base_val, base_all = fit_scores[0], val_scores[0], overall_scores[0]
            base_doc_bpb = all_bits[0][fit_mask] / bytes_np[fit_mask]

            best_idx = 0
            best_fit_gain = 0.0
            best_win_rate = 0.0
            for ci in range(1, n_cand):
                fg = base_fit - fit_scores[ci]
                c_doc_bpb = all_bits[ci][fit_mask] / bytes_np[fit_mask]
                wr = float(np.sum(bytes_np[fit_mask][c_doc_bpb < base_doc_bpb - 1e-6]) / fit_b)
                if fg >= 0.00015 and wr >= 0.55 and fg > best_fit_gain:
                    best_idx = ci
                    best_fit_gain = fg
                    best_win_rate = wr

            cau_diff = 0.0
            if best_idx > 0:
                val_gain = base_val - val_scores[best_idx]
                all_gain = base_all - overall_scores[best_idx]
                if val_gain > 0.0 and all_gain >= 0.00015:
                    cand = dict(candidates[best_idx])
                    cand["lr"] = round(float(cand["lr"]) * 0.94, 6)
                    cau_diff = verify_upper_dyn_causality(model, ctok, device, seq_len, cand, pointer=pointer)
                    if math.isfinite(cau_diff) and cau_diff <= 1e-4:
                        chosen = cand
                        status = f"enabled:{cand['name']}"
                    else:
                        chosen = static_cfg
                        status = f"rejected_causality:{cau_diff:.3e}"
                else:
                    chosen = static_cfg
                    status = f"rejected_val:val_gain={val_gain:+.6f}"
            else:
                val_gain = 0.0
                all_gain = 0.0
                status = "kept_static"

            info = {
                "status": status,
                "n_valid_docs": int(valid.sum()),
                "n_fit_docs": int(fit_mask.sum()),
                "n_val_docs": int(val_mask.sum()),
                "total_arg_bytes": int(round(tot_b)),
                "base_all_bpb": round(base_all, 6),
                "base_val_bpb": round(base_val, 6),
                "best_cand_name": str(candidates[best_idx]["name"]),
                "best_fit_gain_bpb": round(best_fit_gain, 6),
                "best_val_gain_bpb": round(val_gain, 6),
                "best_all_gain_bpb": round(all_gain, 6),
                "best_win_rate": round(best_win_rate, 3),
                "cand_all_bpb": {str(c["name"]): round(overall_scores[i], 6) for i, c in enumerate(candidates)},
                "cand_val_bpb": {str(c["name"]): round(val_scores[i], 6) for i, c in enumerate(candidates)},
                "cand_s": {str(c["name"]): cand_times[i] for i, c in enumerate(candidates)},
                "causal_max_diff": float(cau_diff),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
            print("[upper_dyneval]", info, flush=True)

    pkg = [chosen, info]
    if use_ddp:
        dist.broadcast_object_list(pkg, src=0)
    return pkg[0], pkg[1]


def calibrate_head_3ts_dyneval(
    model, ctok, head_fisher, holdout_texts, seq_len, device, rank, world, use_ddp,
    pointer=None, upper_dyn_cfg=None, smoke_mode=False, precomputed=None,
):
    """Stage-2 Fast Fine-Chunk `3TS Spherical Head DynEval` calibrated ON TOP OF `(upper_dyn_cfg + pointer)`.

    Caches `h_r` (and baseline `out_r_base` bits) ONCE per local window, then sweeps 8 zero-autograd
    3TS Krause-RMS Spherical + Bijective Escape-Conjugate + Cache-Tilted configs in seconds on 8xH100!
    """
    t0 = time.perf_counter()
    off_cfg = {
        "name": "head3ts_off", "enabled": False, "head_mode": "sph_multits", "chunk": 128,
        "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0,
        "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "lr_head": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return off_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    if precomputed is None:
        precomputed = _extract_holdout_windows(ctok, holdout_texts, seq_len, rank, world, smoke_mode=smoke_mode)
    windows, doc_bytes_np = precomputed

    # Prepare base wrapper (Stage-1 UpperDynEval + SessionPointer, NO 3TS yet)
    use_upper = bool(upper_dyn_cfg and upper_dyn_cfg.get("enabled") and float(upper_dyn_cfg.get("lr", 0.0)) > 0.0)
    base_wrap = M._M(model, ctok, device, seq_len, head_fisher=head_fisher, upper_dyn_cfg=upper_dyn_cfg, pointer=pointer)
    role_tbl = base_wrap._role_tbl
    eos_id = base_wrap.eos_id
    eot_id = base_wrap.eot_id

    # Compute & cache (h_r, w_tgt, w_np, reset_np, base_bits) ONCE per local window
    ln2 = math.log(2.0)
    doc_bits_base = torch.zeros(n_docs, dtype=torch.float64, device=device)
    cached_h = []
    with torch.no_grad():
        for d, y, idx in windows:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            if use_upper:
                ud = upper_dyn_cfg
                out_r, h_r, h_mid_r = DU.chunked_upper_dyneval(
                    model, y_t, base_wrap._rope, role_tbl, eos_id, eot_id, y,
                    chunk_size=int(ud.get("chunk", 2048)),
                    lr=float(ud.get("lr", 0.0)),
                    decay=float(ud.get("decay", 0.02)),
                    beta2=float(ud.get("beta2", 0.9)),
                    adapt_start=int(ud.get("adapt_start", max(len(model.layers) // 2, len(model.layers) - 4))),
                    scope=str(ud.get("scope", "upper_mlp_only")),
                    w_tool_call=float(ud.get("w_tool_call", 1.5)),
                    w_tool_ident=float(ud.get("w_tool_ident", 0.90)),
                    w_tool_other=float(ud.get("w_tool_other", 0.45)),
                    w_think_ident=float(ud.get("w_think_ident", 0.12)),
                    grad_clip=float(ud.get("grad_clip", 1.0)),
                    return_mid=True,
                )
            else:
                cu, ml, pos, dk = M.doc_boundaries_and_pos(y_t[None], eos_id=eos_id)
                lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
                sink_loc = (~dk) | (y_t == eot_id) if eot_id >= 0 else (~dk)
                h_r, h_mid_r = model.hidden(
                    y_t, base_wrap._rope[0].index_select(0, pos), base_wrap._rope[1].index_select(0, pos),
                    dk, cu, ml, log_pos=lp, sink_local=sink_loc, return_mid=True,
                )
                out_r = M.fp32_linear(h_r, model.lm_head.weight)

            logits_base = base_wrap._apply_pointer_and_bonus(y_t, y, h_r, out_r, h_mid=h_mid_r)
            bits = 0.0
            for i in range(0, len(idx), 512):
                z = torch.as_tensor(idx[i : i + 512], dtype=torch.long, device=device)
                bits += float(F.cross_entropy(logits_base.index_select(0, z), y_t[z + 1], reduction="sum").item()) / ln2
            doc_bits_base[d] += bits
            w_np, reset_np = M.compute_causal_role_and_reset(y, role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            cached_h.append((d, y, y_t, idx, h_r, h_mid_r, w_tgt, w_np, reset_np))
            del out_r, logits_base

    if use_ddp:
        dist.all_reduce(doc_bits_base, op=dist.ReduceOp.SUM)

    Wh0 = model.lm_head.weight.detach().float()
    hf_t = base_wrap.head_fisher
    bij_lut = base_wrap._bij_lut

    if smoke_mode:
        c_sm = max(64, seq_len // 4)
        candidates = [
            off_cfg,
            {"name": "3ts_smoke_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": c_sm, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_smoke_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": c_sm, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90},
        ]
    else:
        candidates = [
            off_cfg,
            # Fast non-tilted Per-Row Spherical 2TS & 3TS at chunk=512 / chunk=256 (gamma_neg=1.0, r0_pow=1.0).
            # Clean 2TS (eta_ultra=0, gamma_conj=0) beat 3TS+conj by -0.00121 BPB in H100 ablation (sr-64 #39508ad).
            {"name": "2ts_512_xlo", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.14, "eta_slow": 0.05, "dec_ultra": 0.50, "dec_fast": 0.120, "dec_slow": 0.012, "max_rel_tan": 0.26, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "2ts_512_lo", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.24, "eta_slow": 0.09, "dec_ultra": 0.50, "dec_fast": 0.120, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_ultra": 0.50, "dec_fast": 0.150, "dec_slow": 0.015, "max_rel_tan": 0.30, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "2ts_256_lo", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.22, "eta_slow": 0.08, "dec_ultra": 0.42, "dec_fast": 0.090, "dec_slow": 0.008, "max_rel_tan": 0.28, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.12, "dec_ultra": 0.42, "dec_fast": 0.100, "dec_slow": 0.008, "max_rel_tan": 0.30, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "2ts_256_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.12, "dec_ultra": 0.42, "dec_fast": 0.100, "dec_slow": 0.008, "max_rel_tan": 0.30, "gamma_conj": 0.10, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_512_xlo", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.12, "eta_fast": 0.20, "eta_slow": 0.08, "dec_ultra": 0.50, "dec_fast": 0.160, "dec_slow": 0.016, "max_rel_tan": 0.26, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_512_bal", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.20, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.50, "dec_fast": 0.180, "dec_slow": 0.018, "max_rel_tan": 0.30, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_256_bal", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.20, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.42, "dec_fast": 0.120, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.00, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.20, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.42, "dec_fast": 0.120, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.12, "gamma_neg": 1.0, "r0_pow": 1.0},
        ]

    n_cand = len(candidates)
    all_bits = [doc_bits_base.cpu().numpy()] + [None] * (n_cand - 1)
    cand_times = [0.0] * n_cand

    for ci in range(1, n_cand):
        c_cfg = candidates[ci]
        tc0 = time.perf_counter()
        doc_bits = torch.zeros(n_docs, dtype=torch.float64, device=device)
        with torch.no_grad():
            for d, y, y_t, idx, h_r, h_mid_r, w_tgt, w_np, reset_np in cached_h:
                out_r = M.dyn_logits_from_h_static(
                    Wh0, h_r, y_t, w_tgt, w_np, reset_np, hf_t, c_cfg, bij_lut=bij_lut,
                )
                logits = base_wrap._apply_pointer_and_bonus(y_t, y, h_r, out_r, h_mid=h_mid_r)
                bits = 0.0
                for i in range(0, len(idx), 512):
                    z = torch.as_tensor(idx[i : i + 512], dtype=torch.long, device=device)
                    bits += float(F.cross_entropy(logits.index_select(0, z), y_t[z + 1], reduction="sum").item()) / ln2
                doc_bits[d] += bits
                del out_r, logits
        if use_ddp:
            dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        all_bits[ci] = doc_bits.cpu().numpy()
        cand_times[ci] = round(time.perf_counter() - tc0, 2)

    del cached_h
    if device.type == "cuda":
        torch.cuda.empty_cache()

    chosen = off_cfg
    info = {}
    if rank == 0:
        bytes_np = doc_bytes_np
        valid = bytes_np > 0
        fit_mask = np.asarray([(i % 5 != 0) and valid[i] for i in range(n_docs)], dtype=bool)
        val_mask = np.asarray([(i % 5 == 0) and valid[i] for i in range(n_docs)], dtype=bool)
        if not fit_mask.any():
            fit_mask = valid
        if not val_mask.any():
            val_mask = valid

        tot_b = float(bytes_np[valid].sum())
        fit_b = float(bytes_np[fit_mask].sum())
        val_b = float(bytes_np[val_mask].sum())

        if tot_b <= 0 or fit_b <= 0:
            info = {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}
        else:
            overall_scores = [float(b[valid].sum() / tot_b) for b in all_bits]
            fit_scores = [float(b[fit_mask].sum() / fit_b) for b in all_bits]
            val_scores = [float(b[val_mask].sum() / val_b) for b in all_bits]
            base_fit, base_val, base_all = fit_scores[0], val_scores[0], overall_scores[0]
            base_doc_bpb = all_bits[0][fit_mask] / bytes_np[fit_mask]

            best_idx = 0
            best_fit_gain = 0.0
            best_win_rate = 0.0
            for ci in range(1, n_cand):
                fg = base_fit - fit_scores[ci]
                c_doc_bpb = all_bits[ci][fit_mask] / bytes_np[fit_mask]
                wr = float(np.sum(bytes_np[fit_mask][c_doc_bpb < base_doc_bpb - 1e-6]) / fit_b)
                if fg >= 0.00010 and wr >= 0.55 and fg > best_fit_gain:
                    best_idx = ci
                    best_fit_gain = fg
                    best_win_rate = wr

            cau_diff = 0.0
            if best_idx > 0:
                val_gain = base_val - val_scores[best_idx]
                all_gain = base_all - overall_scores[best_idx]
                if val_gain > 0.0 and all_gain >= 0.00010:
                    cand = dict(candidates[best_idx])
                    for k_lr in ("eta_ultra", "eta_fast", "eta_slow"):
                        cand[k_lr] = round(float(cand[k_lr]) * 0.95, 6)
                    cau_diff = verify_upper_dyn_causality(
                        model, ctok, device, seq_len, upper_dyn_cfg,
                        pointer=pointer, dyn_cfg=cand, head_fisher=head_fisher,
                    )
                    if math.isfinite(cau_diff) and cau_diff <= 1e-4:
                        chosen = cand
                        status = f"enabled:{cand['name']}"
                    else:
                        chosen = off_cfg
                        status = f"rejected_causality:{cau_diff:.3e}"
                else:
                    chosen = off_cfg
                    status = f"rejected_val:val_gain={val_gain:+.6f}"
            else:
                val_gain = 0.0
                all_gain = 0.0
                status = "kept_off"

            info = {
                "status": status,
                "base_all_bpb": round(base_all, 6),
                "base_val_bpb": round(base_val, 6),
                "best_cand_name": str(candidates[best_idx]["name"]),
                "best_fit_gain_bpb": round(best_fit_gain, 6),
                "best_val_gain_bpb": round(val_gain, 6),
                "best_all_gain_bpb": round(all_gain, 6),
                "best_win_rate": round(best_win_rate, 3),
                "cand_all_bpb": {str(c["name"]): round(overall_scores[i], 6) for i, c in enumerate(candidates)},
                "cand_val_bpb": {str(c["name"]): round(val_scores[i], 6) for i, c in enumerate(candidates)},
                "cand_s": {str(c["name"]): cand_times[i] for i, c in enumerate(candidates)},
                "causal_max_diff": float(cau_diff),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
            print("[head_3ts_dyneval]", info, flush=True)

    pkg = [chosen, info]
    if use_ddp:
        dist.broadcast_object_list(pkg, src=0)
    return pkg[0], pkg[1]


def calibrate_ensemble_mixer(
    members_wrap, ctok, holdout_texts, seq_len, device, rank, world, use_ddp,
    smoke_mode=False, precomputed=None,
):
    """Calibrate multi-model probability-space (`prob_mix`) vs logit-space (`logit_mix`) weights & temperatures
    across K >= 2 diverse `_M` members on the 80% `fit` holdout split, strictly validated on the 20% `val` split.

    Returns `(mixer_cfg, info)` where `mixer_cfg = {"mode": "prob_mix"|"logit_mix", "weights": [...], "temps": [...]}`.
    """
    t0 = time.perf_counter()
    K = len(members_wrap)
    default_cfg = {"mode": "prob_mix", "weights": [1.0 / K] * K, "temps": [1.0] * K}
    n_docs = len(holdout_texts)
    if K <= 1 or n_docs == 0:
        return default_cfg, {"status": "single_or_empty", "cal_s": 0.0}

    if precomputed is None:
        precomputed = _extract_holdout_windows(ctok, holdout_texts, seq_len, rank, world, smoke_mode=smoke_mode)
    windows, doc_bytes_np = precomputed

    # Cache ONLY scored tool_args positions `[N_scored_local, V]` per member (BF16 on device — ~200MB/member/rank)
    fit_logits = [[] for _ in range(K)]
    fit_targets = []
    val_logits = [[] for _ in range(K)]
    val_targets = []
    member_bits = torch.zeros((K, n_docs), dtype=torch.float64, device=device)
    ln2 = math.log(2.0)

    with torch.no_grad():
        for d, y, idx in windows:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            z = torch.as_tensor(idx, dtype=torch.long, device=device)
            tgt = y_t[z + 1]
            is_val = (d % 5 == 0)
            for k, wrap_k in enumerate(members_wrap):
                lg_full = wrap_k.logits(y_t[None])[0]
                lg_sel = lg_full.index_select(0, z)
                member_bits[k, d] += float(F.cross_entropy(lg_sel, tgt, reduction="sum").item()) / ln2
                lg_bf16 = lg_sel.to(torch.bfloat16)
                if is_val:
                    val_logits[k].append(lg_bf16)
                else:
                    fit_logits[k].append(lg_bf16)
                del lg_full, lg_sel
            if is_val:
                val_targets.append(tgt)
            else:
                fit_targets.append(tgt)

    if use_ddp:
        dist.all_reduce(member_bits, op=dist.ReduceOp.SUM)

    # Concatenate local scored tensors
    has_fit = len(fit_targets) > 0
    has_val = len(val_targets) > 0
    f_tgts = torch.cat(fit_targets, dim=0) if has_fit else torch.empty(0, dtype=torch.long, device=device)
    v_tgts = torch.cat(val_targets, dim=0) if has_val else torch.empty(0, dtype=torch.long, device=device)
    f_lgs = [torch.cat(fit_logits[k], dim=0) if has_fit else None for k in range(K)]
    v_lgs = [torch.cat(val_logits[k], dim=0) if has_val else None for k in range(K)]
    del fit_logits, val_logits, fit_targets, val_targets

    def _eval_mix_nll(lgs_list, tgts, mode, weights, temps):
        """Returns global (sum_nll, count) across all ranks."""
        local_nll = 0.0
        n_loc = int(tgts.numel())
        if n_loc > 0:
            bs = 256
            w_t = torch.tensor(weights, dtype=torch.float32, device=device)
            w_t = w_t / w_t.sum().clamp_min(1e-12)
            log_w = torch.log(w_t.clamp_min(1e-12))
            with torch.no_grad():
                for i in range(0, n_loc, bs):
                    j = min(n_loc, i + bs)
                    if mode == "prob_mix":
                        acc = None
                        for k in range(K):
                            if weights[k] <= 0.0:
                                continue
                            lp = F.log_softmax(lgs_list[k][i:j].float() / float(temps[k]), dim=-1) + log_w[k]
                            acc = lp if acc is None else torch.logaddexp(acc, lp)
                        local_nll += float(F.nll_loss(acc, tgts[i:j], reduction="sum").item())
                    else:
                        acc = None
                        for k in range(K):
                            if weights[k] <= 0.0:
                                continue
                            term = lgs_list[k][i:j].float() * (float(weights[k]) / float(temps[k]))
                            acc = term if acc is None else (acc + term)
                        local_nll += float(F.cross_entropy(acc, tgts[i:j], reduction="sum").item())
        stats = torch.tensor([local_nll, float(n_loc)], dtype=torch.float64, device=device)
        if use_ddp:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        return float(stats[0].item()), float(stats[1].item())

    def _fit_params(mode: str, n_steps: int = 80):
        """Distributed Adam optimization of simplex weights + positive temperatures on `fit` split."""
        alpha = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
        log_temp = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([alpha, log_temp], lr=0.06)
        n_loc = int(f_tgts.numel())
        tot_n = torch.tensor([float(n_loc)], dtype=torch.float32, device=device)
        if use_ddp:
            dist.all_reduce(tot_n, op=dist.ReduceOp.SUM)
        denom = float(tot_n.item())
        if denom <= 0:
            return [1.0 / K] * K, [1.0] * K

        bs = 256
        with torch.enable_grad():
            for _ in range(n_steps):
                opt.zero_grad()
                if n_loc > 0:
                    for i in range(0, n_loc, bs):
                        j = min(n_loc, i + bs)
                        w = torch.softmax(alpha, dim=0)
                        temps = torch.exp(log_temp.clamp(-0.6, 0.6))
                        if mode == "prob_mix":
                            log_w = torch.log(w.clamp_min(1e-12))
                            acc = None
                            for k in range(K):
                                lp = F.log_softmax(f_lgs[k][i:j].float() / temps[k], dim=-1) + log_w[k]
                                acc = lp if acc is None else torch.logaddexp(acc, lp)
                            loss = F.nll_loss(acc, f_tgts[i:j], reduction="sum") / denom
                        else:
                            acc = None
                            for k in range(K):
                                term = f_lgs[k][i:j].float() * (w[k] / temps[k])
                                acc = term if acc is None else (acc + term)
                            loss = F.cross_entropy(acc, f_tgts[i:j], reduction="sum") / denom
                        loss.backward()
                else:
                    # Keep zero grads so all_reduce stays aligned across ranks
                    alpha.grad = torch.zeros_like(alpha)
                    log_temp.grad = torch.zeros_like(log_temp)
                if use_ddp:
                    dist.all_reduce(alpha.grad, op=dist.ReduceOp.SUM)
                    dist.all_reduce(log_temp.grad, op=dist.ReduceOp.SUM)
                opt.step()

        with torch.no_grad():
            w_out = torch.softmax(alpha, dim=0).cpu().tolist()
            t_out = torch.exp(log_temp.clamp(-0.6, 0.6)).cpu().tolist()
        return [round(float(x), 5) for x in w_out], [round(float(x), 5) for x in t_out]

    n_opt_steps = 25 if smoke_mode else 75
    w_prob, t_prob = _fit_params("prob_mix", n_steps=n_opt_steps)
    w_logit, t_logit = _fit_params("logit_mix", n_steps=n_opt_steps)

    # Build candidate list: each individual member + equal prob_mix + fitted prob_mix + fitted logit_mix
    cand_list = []
    for k in range(K):
        wk = [1.0 if j == k else 0.0 for j in range(K)]
        cand_list.append((f"single_m{k}", "prob_mix", wk, [1.0] * K))
    cand_list.append(("equal_prob_mix", "prob_mix", [1.0 / K] * K, [1.0] * K))
    cand_list.append(("fitted_prob_mix", "prob_mix", w_prob, t_prob))
    cand_list.append(("fitted_logit_mix", "logit_mix", w_logit, t_logit))

    results = []
    for name, mode, w_c, t_c in cand_list:
        fit_nll, _ = _eval_mix_nll(f_lgs, f_tgts, mode, w_c, t_c)
        val_nll, _ = _eval_mix_nll(v_lgs, v_tgts, mode, w_c, t_c)
        results.append((name, mode, w_c, t_c, fit_nll, val_nll))

    del f_lgs, v_lgs, f_tgts, v_tgts
    if device.type == "cuda":
        torch.cuda.empty_cache()

    chosen = default_cfg
    info = {}
    if rank == 0:
        bytes_np = doc_bytes_np
        valid = bytes_np > 0
        fit_mask = np.asarray([(i % 5 != 0) and valid[i] for i in range(n_docs)], dtype=bool)
        val_mask = np.asarray([(i % 5 == 0) and valid[i] for i in range(n_docs)], dtype=bool)
        fit_b = max(1.0, float(bytes_np[fit_mask].sum()))
        val_b = max(1.0, float(bytes_np[val_mask].sum()))
        tot_b = max(1.0, float(bytes_np[valid].sum()))

        mb_np = member_bits.cpu().numpy()
        member_all_bpb = [round(float(mb_np[k, valid].sum() / tot_b), 6) for k in range(K)]
        member_val_bpb = [round(float(mb_np[k, val_mask].sum() / val_b), 6) for k in range(K)]

        # Best single member on fit & val
        single_res = results[:K]
        best_single_idx = min(range(K), key=lambda k: single_res[k][4])
        best_single_fit_bpb = single_res[best_single_idx][4] / ln2 / fit_b
        best_single_val_bpb = single_res[best_single_idx][5] / ln2 / val_b

        # Pick best candidate on `fit`, gated strictly on `val` beating best single member
        ens_res = results[K:]
        ens_res_sorted = sorted(ens_res, key=lambda r: r[4])  # best fit NLL first
        picked = None
        for r in ens_res_sorted:
            r_val_bpb = r[5] / ln2 / val_b
            if r_val_bpb < best_single_val_bpb:
                picked = r
                break

        if picked is not None:
            chosen = {"mode": picked[1], "weights": picked[2], "temps": picked[3], "name": picked[0]}
            status = f"enabled:{picked[0]}"
            chosen_val_bpb = picked[5] / ln2 / val_b
        else:
            # Fall back to best single member so ensembling can never degrade val BPB
            bs = single_res[best_single_idx]
            chosen = {"mode": "prob_mix", "weights": bs[2], "temps": bs[3], "name": bs[0]}
            status = f"fallback_single:{bs[0]}"
            chosen_val_bpb = best_single_val_bpb

        info = {
            "status": status,
            "K": K,
            "member_all_bpb": member_all_bpb,
            "member_val_bpb": member_val_bpb,
            "best_single_fit_bpb": round(best_single_fit_bpb, 6),
            "best_single_val_bpb": round(best_single_val_bpb, 6),
            "chosen_val_bpb": round(chosen_val_bpb, 6),
            "val_gain_vs_best_single_bpb": round(best_single_val_bpb - chosen_val_bpb, 6),
            "candidates": {
                r[0]: {
                    "mode": r[1],
                    "fit_bpb": round(r[4] / ln2 / fit_b, 6),
                    "val_bpb": round(r[5] / ln2 / val_b, 6),
                    "weights": r[2],
                    "temps": r[3],
                }
                for r in results
            },
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        print("[ensemble_mixer]", info, flush=True)

    pkg = [chosen, info]
    if use_ddp:
        dist.broadcast_object_list(pkg, src=0)
    return pkg[0], pkg[1]


def calibrate_dynamic_eval(
    model, ctok, head_fisher, holdout_texts, seq_len, dyn_chunk, device, rank, world, use_ddp,
    smoke_mode=False, pointer=None, upper_dyn_cfg=None, dyn_cfg=None, wrapper=None, precomputed=None,
):
    """Fit & strictly validate RenderCopy (`Bonus`) ON TOP OF any wrapper (`_M` or `_EnsembleM`)
    using window-balanced 8-GPU sharding.
    """
    t0 = time.perf_counter()
    wrap = wrapper if wrapper is not None else M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, upper_dyn_cfg=upper_dyn_cfg, pointer=pointer,
    )
    if precomputed is None:
        windows, doc_bytes_np = _extract_holdout_windows(ctok, holdout_texts, seq_len, rank, world, smoke_mode=smoke_mode)
    else:
        windows, doc_bytes_np = precomputed

    samples = [[], []]
    raw_nll = np.zeros(2, dtype=np.float64)
    with torch.no_grad():
        for d, y, idx in windows:
            part = int(d % 5 == 0)
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = wrap.logits(y_t[None])[0]
            p, c, f = R.candidates(y, ctok)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(idx), 256):
                z = torch.as_tensor(idx[i : i + 256], dtype=torch.long, device=device)
                lg = logits.index_select(0, z)
                raw_nll[part] += float(F.cross_entropy(lg, y_t[z + 1], reduction="sum").item())
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i : i + 512], dtype=torch.long, device=device)
                ck = torch.as_tensor(c[i : i + 512], dtype=torch.long, device=device)
                fk = torch.as_tensor(f[i : i + 512], dtype=torch.long, device=device)
                lg = logits.index_select(0, z)
                g, lse, lp = R.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del logits

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]), raw_nll)
    allparts = [None] * world
    if use_ddp:
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    cfg = {"enabled": False}
    info = {}
    if rank == 0:
        train = flatten([s[0] for s in allparts if s[0] is not None])
        val = flatten([s[1] for s in allparts if s[1] is not None])
        tot_nll = np.sum([s[2] for s in allparts], axis=0)
        n_docs = len(holdout_texts)
        val_bytes = float(sum(doc_bytes_np[i] for i in range(n_docs) if i % 5 == 0))
        if train is not None and val is not None and len(train[0]) > 0 and len(val[0]) > 0:
            data = tuple(v.to(device) for v in train)
            valid = tuple(v.to(device) for v in val)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50)) * hit).sum(1))

            n_iters = 40 if smoke_mode else 400
            with torch.enable_grad():
                for _ in range(n_iters):
                    ind = torch.randint(len(data[0]), (min(512, len(data[0])),), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(cost(*(v[i : i + 1024] for v in valid)).sum().item() for i in range(0, len(valid[0]), 1024))
            info = {
                "val_docs": sum(i % 5 == 0 for i in range(n_docs)),
                "val_baseline_bpb": round(float(tot_nll[1] / max(1.0, val_bytes) / math.log(2.0)), 6),
                "val_gain_bpb": round(float(gain / max(1.0, val_bytes) / math.log(2.0)), 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
            print("[rendercopy]", info, flush=True)
            if gain > 0:
                cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
        else:
            info = {"status": "insufficient_samples", "cal_s": round(time.perf_counter() - t0, 2)}

    pkg = [cfg, info]
    if use_ddp:
        dist.broadcast_object_list(pkg, src=0)
    return pkg[0], pkg[1]
