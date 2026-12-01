"""Out-of-sample stacked calibration of 3TS Spherical Head DynEval + 4-Emission GutterSessionPointer."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
from pointer import SessionPointer, build_gutter_tables, call_positions


def verify_stack_causality(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher: torch.Tensor,
    pointer: SessionPointer,
) -> float:
    """Prefix-invariance causality check on the full stacked `(trunk + dyn_eval + GutterSessionPointer)` wrapper."""
    T_test = min(int(seq_len), 384)
    if T_test < 32:
        return 0.0
    w_test = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer)
    g = torch.Generator(device="cpu").manual_seed(20261201)
    V = int(ctok.vocab_size)
    ids1 = torch.randint(0, V, (1, T_test), generator=g, dtype=torch.long)
    # Inject synthetic `<tool_response>` cat-n lines + `<tool_call>` block in both prefix and suffix so pointer fires!
    tc_en = w_test.tc_enter_id
    tc_ex = w_test.tc_leave_id
    if tc_en >= 0 and tc_ex >= 0 and T_test >= 128:
        ids1[0, 64] = tc_en
        ids1[0, 140] = tc_ex
        ids1[0, 220] = tc_en
    ids2 = ids1.clone()
    cut = (2 * T_test) // 3
    ids2[:, cut:] = (ids2[:, cut:] + 19) % V
    out1 = w_test.logits(ids1)[:, :cut, :].float()
    out2 = w_test.logits(ids2)[:, :cut, :].float()
    if not (torch.isfinite(out1).all() and torch.isfinite(out2).all()):
        return float("inf")
    return float((out1 - out2).abs().max().item())


def _eval_pointer_on_window(
    pointer: SessionPointer,
    ids_1d: torch.Tensor,
    h_static: torch.Tensor,
    dk_r: torch.Tensor,
    base_logits: torch.Tensor,
    tc_enter_id: int,
    tc_leave_id: int,
    eot_id: int,
    eos_id: int,
) -> torch.Tensor:
    out = base_logits.clone()
    all_ix = call_positions(ids_1d, tc_enter_id, tc_leave_id, eot_id)
    if all_ix.numel() == 0:
        return out
    state = pointer.prepare(ids_1d, h_static, doc_keep=dk_r, eos_id=eos_id)
    for ix in all_ix.split(128):
        if ix.numel() > 0:
            out[ix] = pointer(ids_1d, h_static, ix, out[ix], state)
    return out


def fit_and_calibrate(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    toks,
    cats,
    offs: np.ndarray,
    tagger,
    holdout_docs: list,
    holdout_texts: list,
    span_mask_fn,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    out_dir: str,
    enable_dyn: bool = True,
    smoke_mode: bool = False,
):
    """Jointly calibrates 3TS Spherical Head DynEval and fits 4-Emission GutterSessionPointer out-of-sample.

    Splits unseen `holdout_docs` (`80` docs never seen by trunk) into:
      - `ptr_fit` (`64` docs): selects `dyn_cfg` AND runs Phase-B out-of-sample Wolpert stacking of `SessionPointer`
        directly on top of post-DynEval logits (`fixing sr-45's in-sample trunk gate bias + dyn_eval bypass`).
      - `cal_val` (`16` untouched docs): leak-free paired evaluation of all 4 arms
        (`trunk_static`, `trunk_dyn`, `static+pointer`, `dyn+pointer`) + monotonic safety gate.
    """
    t0 = time.perf_counter()
    dim = int(model.c["hidden"])
    T = int(seq_len)
    eos_id = int(model.c["eos_id"])
    ln2 = math.log(2.0)

    canon_t, emissions_t, flags_t = build_gutter_tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, canon_t, emissions_t, flags_t, use_gutter_skip=True).to(device)
    if use_ddp and world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    w_helper = M._M(model, ctok, device, T, dyn_cfg=static_cfg, head_fisher=head_fisher)
    eot_id_h = int(w_helper.eot_id)
    tc_en = int(w_helper.tc_enter_id)
    tc_ex = int(w_helper.tc_leave_id)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    Wh0 = model.lm_head.weight.detach().float()
    W_bf16 = model.lm_head.weight.detach().to(torch.bfloat16 if device.type == "cuda" else torch.float32)

    n_hold = min(len(holdout_docs), len(holdout_texts))
    if n_hold >= 8:
        n_val = min(16, max(2, n_hold // 5))
        ptr_fit_local_idx = list(range(0, n_hold - n_val))
        cal_val_local_idx = list(range(n_hold - n_val, n_hold))
    elif n_hold >= 2:
        ptr_fit_local_idx = list(range(0, n_hold - 1))
        cal_val_local_idx = [n_hold - 1]
    else:
        ptr_fit_local_idx = list(range(n_hold))
        cal_val_local_idx = list(range(n_hold))

    def _build_cached_windows(local_indices: list):
        my_list = local_indices[rank::world]
        wins = []
        min_toks = max(32, min(64, int(dyn_chunk)))
        with torch.no_grad():
            for li in my_list:
                text = holdout_texts[li]
                if not text:
                    continue
                if smoke_mode and len(text) > T * 16:
                    text = text[: T * 16]
                ids_list = w_helper.tokenize(text)
                if len(ids_list) <= min_toks:
                    continue
                a_mask, a_bytes = span_mask_fn(text, w_helper)
                if a_bytes <= 0 or a_mask is None:
                    continue
                S = max(1, T // 2)
                lo, prev = 0, 0
                n_tok = len(ids_list)
                while lo < n_tok:
                    hi = min(lo + T, n_tok)
                    sf = max(1, prev - lo)
                    win_ids_list = ids_list[lo:hi]
                    win_mask_np = a_mask[lo:hi]
                    if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
                        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                        cos_r = rope_cos.index_select(0, pos_r)
                        sin_r = rope_sin.index_select(0, pos_r)
                        ids_1d = ids_2d.reshape(-1)
                        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                        h_static = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=lp_r, sink_local=sink_r,
                        ).detach()
                        w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                        sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                        all_ix = call_positions(ids_1d[:-1], tc_en, tc_ex, eot_id_h)
                        if all_ix.numel() == 0:
                            # Fallback to scored positions if no explicit <tool_call> tag in window
                            all_ix = torch.nonzero(
                                torch.from_numpy(win_mask_np[1:]).to(device=device, dtype=torch.bool), as_tuple=False
                            ).flatten()
                        wins.append({
                            "li": li,
                            "a_bytes": float(a_bytes),
                            "sf": sf,
                            "ids_1d": ids_1d,
                            "dk_r": dk_r,
                            "sel_mask": sel_mask,
                            "h_static": h_static,
                            "w_tgt": w_tgt,
                            "w_np": w_np,
                            "reset_np": reset_np,
                            "qi": all_ix,
                        })
                    if hi == n_tok:
                        break
                    prev = hi
                    lo += S
        return wins

    fit_wins = _build_cached_windows(ptr_fit_local_idx)
    val_wins = _build_cached_windows(cal_val_local_idx)

    # ---- Step 1: Select best 3TS Spherical Head DynEval preset on `ptr_fit` windows (zero trunk recompute) ----
    candidates = [
        static_cfg,
        {"name": "2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.11, "dec_slow": 0.008, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.22, "eta_fast": 0.24, "eta_slow": 0.10, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[2], candidates[4]]
    if not enable_dyn:
        candidates = [static_cfg]

    n_cand = len(candidates)
    n_fit_docs = max(1, n_hold)
    fit_doc_bits = torch.zeros((n_cand, n_fit_docs), dtype=torch.float64, device=device)
    fit_doc_bytes = torch.zeros((n_fit_docs,), dtype=torch.float64, device=device)

    with torch.no_grad():
        for w in fit_wins:
            fit_doc_bytes[w["li"]] = w["a_bytes"]
        for c_idx, c_cfg in enumerate(candidates):
            for w in fit_wins:
                logits = M.dyn_logits_from_h_static(
                    Wh0, w["h_static"], w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
                    head_fisher, c_cfg, bij_lut=w_helper._bij_lut,
                )
                Tw = w["ids_1d"].shape[0]
                sf = w["sf"]
                nll_bits = F.cross_entropy(logits[sf - 1:Tw - 1], w["ids_1d"][sf:Tw], reduction="none") / ln2
                fit_doc_bits[c_idx, w["li"]] += float(nll_bits[w["sel_mask"]].double().sum().item())
                del logits

    if use_ddp and world > 1:
        dist.all_reduce(fit_doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(fit_doc_bytes, op=dist.ReduceOp.SUM)

    valid_fit = fit_doc_bytes > 0
    best_dyn_cfg = static_cfg
    cand_scores = {}
    if enable_dyn and int(valid_fit.sum().item()) > 0 and n_cand > 1:
        tot_fit_b = float(fit_doc_bytes[valid_fit].sum().item())
        c_bpb = (fit_doc_bits[:, valid_fit].sum(dim=1) / max(1.0, tot_fit_b)).cpu().tolist()
        per_d = (fit_doc_bits[:, valid_fit] / fit_doc_bytes[valid_fit].unsqueeze(0)).cpu().numpy()
        cand_scores = {str(c.get("name", i)): round(c_bpb[i], 6) for i, c in enumerate(candidates)}
        best_i, best_g = 0, 0.0
        for ci in range(1, n_cand):
            g = c_bpb[0] - c_bpb[ci]
            wr = float(np.mean(per_d[ci] < per_d[0] - 1e-6))
            if g >= 0.00015 and wr >= 0.55 and g > best_g:
                best_i, best_g = ci, g
        if best_i > 0:
            best_dyn_cfg = dict(candidates[best_i])
            for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
                if k_lr in best_dyn_cfg and float(best_dyn_cfg[k_lr]) > 0.0:
                    best_dyn_cfg[k_lr] = round(float(best_dyn_cfg[k_lr]) * 0.94, 6)

    # Pre-cache compact `qi` logits (`BF16`) on `fit_wins` for ultra-fast Phase-B out-of-sample pointer stacking!
    use_cand_dyn = bool(best_dyn_cfg.get("enabled", False))
    with torch.no_grad():
        for w in fit_wins:
            qi = w["qi"]
            if qi.numel() == 0:
                w["lm_dyn_qi"] = None
                continue
            if use_cand_dyn:
                full_l = M.dyn_logits_from_h_static(
                    Wh0, w["h_static"], w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
                    head_fisher, best_dyn_cfg, bij_lut=w_helper._bij_lut,
                )
                w["lm_dyn_qi"] = full_l.index_select(0, qi).to(torch.bfloat16 if device.type == "cuda" else torch.float32)
                del full_l
            else:
                w["lm_dyn_qi"] = None

    # ---- Step 2: Fit 4-Emission GutterSessionPointer (Phase A diverse warmup + Phase B out-of-sample Wolpert fit) ----
    optim = torch.optim.AdamW(
        head.parameters(), lr=2e-3, weight_decay=5e-3, fused=(device.type == "cuda")
    )
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    hold_set = set(int(x) for x in holdout_docs)
    train_docs = np.asarray(sorted(set(range(len(offs))) - hold_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    n_phase_a = 4 if smoke_mode else 96
    head.train()
    for it in range(n_phase_a):
        doc = int(rng.choice(train_docs))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids_a = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi_np = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi_np) == 0:
            qi_np = np.arange(max(1, len(ids_a) - 1))
        with torch.no_grad():
            cu_a, _, pos_a, dk_a = M.doc_boundaries_and_pos(ids_a[None], eos_id=eos_id)
            lp_a = torch.log1p(pos_a.float() * (1.0 / 16.0))
            sk_a = (~dk_a) | (ids_a == eot_id_h) if eot_id_h >= 0 else (~dk_a)
            h_a = model.hidden(ids_a, rope_cos[pos_a], rope_sin[pos_a], dk_a, cu_a, len(ids_a), log_pos=lp_a, sink_local=sk_a).detach()
        for _ in range(3):
            ix = torch.tensor(rng.choice(qi_np, size=128, replace=len(qi_np) < 128), device=device, dtype=torch.long)
            lm_a = (h_a.index_select(0, ix).to(W_bf16.dtype) @ W_bf16.t()).float()
            tgt_a = ids_a.index_select(0, ix + 1)
            state_a = head.prepare(ids_a, h_a, doc_keep=dk_a, eos_id=eos_id)
            nll, _ = head(ids_a, h_a, ix, lm_a, state_a, tgt_a)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if use_ddp and world > 1:
                grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()
        if it == 64:
            optim.param_groups[0]["lr"] = 1.0e-3

    def _run_phase_b(target_head: SessionPointer, use_dyn_lm: bool, n_steps: int, lr_hi: float = 8e-4, lr_lo: float = 2.5e-4):
        valid_w = [w for w in fit_wins if w["qi"].numel() > 0]
        has_local = 1 if len(valid_w) > 0 else 0
        min_has = torch.tensor([has_local], dtype=torch.long, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(min_has, op=dist.ReduceOp.MIN)
        if int(min_has.item()) == 0:
            return
        opt_b = torch.optim.AdamW(target_head.parameters(), lr=lr_hi, weight_decay=5e-3, fused=(device.type == "cuda"))
        target_head.train()
        for it_b in range(n_steps):
            if it_b == n_steps // 2:
                opt_b.param_groups[0]["lr"] = lr_lo
            w = valid_w[int(rng.integers(len(valid_w)))]
            ids_b = w["ids_1d"]
            h_b = w["h_static"]
            dk_b = w["dk_r"]
            qi_b = w["qi"]
            for _ in range(2):
                sel_k = rng.choice(qi_b.numel(), size=128, replace=qi_b.numel() < 128)
                sel_k_t = torch.tensor(sel_k, device=device, dtype=torch.long)
                ix = qi_b.index_select(0, sel_k_t)
                if use_dyn_lm and w["lm_dyn_qi"] is not None:
                    lm_b = w["lm_dyn_qi"].index_select(0, sel_k_t).float()
                else:
                    lm_b = (h_b.index_select(0, ix).to(W_bf16.dtype) @ W_bf16.t()).float()
                tgt_b = ids_b.index_select(0, ix + 1)
                state_b = target_head.prepare(ids_b, h_b, doc_keep=dk_b, eos_id=eos_id)
                nll, _ = target_head(ids_b, h_b, ix, lm_b, state_b, tgt_b)
                opt_b.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_ddp and world > 1:
                    grad = torch.cat([p.grad.flatten() for p in target_head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    for p, g in zip(target_head.parameters(), grad.split([p.numel() for p in target_head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(target_head.parameters(), 2.0)
                opt_b.step()
        target_head.eval()

    pre_phase_b_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
    n_phase_b = 2 if smoke_mode else 64
    _run_phase_b(head, use_dyn_lm=use_cand_dyn, n_steps=n_phase_b)
    head.eval()

    # ---- Step 3: Leak-free 4-arm evaluation & monotonic safety gate on untouched `cal_val` windows ----
    # Arms: [0: trunk_static, 1: trunk_dyn, 2: static+pointer, 3: dyn+pointer]
    val_bits = torch.zeros((4,), dtype=torch.float64, device=device)
    val_bytes_by_doc = torch.zeros((max(1, n_hold),), dtype=torch.float64, device=device)
    W_t = W_bf16.t()

    with torch.no_grad():
        for w in val_wins:
            val_bytes_by_doc[w["li"]] = w["a_bytes"]
            ids_v = w["ids_1d"]
            h_v = w["h_static"]
            dk_v = w["dk_r"]
            sf = w["sf"]
            Tw = ids_v.shape[0]
            sel = w["sel_mask"]
            tgt_v = ids_v[sf:Tw]

            # Static trunk logits
            stat_l = torch.empty((Tw, int(ctok.vocab_size)), dtype=torch.float32, device=device)
            for a in range(0, Tw, 4096):
                stat_l[a:a + 4096] = (h_v[a:a + 4096].to(W_bf16.dtype) @ W_t).float()
            b0 = F.cross_entropy(stat_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
            val_bits[0] += float(b0[sel].double().sum().item())

            # Static + Pointer
            stat_ptr_l = _eval_pointer_on_window(head, ids_v, h_v, dk_v, stat_l, tc_en, tc_ex, eot_id_h, eos_id)
            b2 = F.cross_entropy(stat_ptr_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
            val_bits[2] += float(b2[sel].double().sum().item())
            del stat_l, stat_ptr_l

            if use_cand_dyn:
                dyn_l = M.dyn_logits_from_h_static(
                    Wh0, h_v, ids_v, w["w_tgt"], w["w_np"], w["reset_np"],
                    head_fisher, best_dyn_cfg, bij_lut=w_helper._bij_lut,
                )
                b1 = F.cross_entropy(dyn_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
                val_bits[1] += float(b1[sel].double().sum().item())

                dyn_ptr_l = _eval_pointer_on_window(head, ids_v, h_v, dk_v, dyn_l, tc_en, tc_ex, eot_id_h, eos_id)
                b3 = F.cross_entropy(dyn_ptr_l[sf - 1:Tw - 1], tgt_v, reduction="none") / ln2
                val_bits[3] += float(b3[sel].double().sum().item())
                del dyn_l, dyn_ptr_l
            else:
                val_bits[1] += float(b0[sel].double().sum().item())
                val_bits[3] += float(b2[sel].double().sum().item())

    if use_ddp and world > 1:
        dist.all_reduce(val_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_bytes_by_doc, op=dist.ReduceOp.SUM)

    tot_val_bytes = float(val_bytes_by_doc.sum().item())
    if tot_val_bytes > 0:
        arm_bpb = (val_bits / tot_val_bytes).cpu().tolist()
    else:
        arm_bpb = [0.0, 0.0, 0.0, 0.0]

    # Causality check on the full stacked wrapper (trunk + CanonicalNGramBank + dyn_eval + GutterSessionPointer)
    cau_diff = verify_stack_causality(model, ctok, device, T, best_dyn_cfg, head_fisher, head)
    cau_ok = math.isfinite(cau_diff) and (cau_diff <= 1e-4)

    if use_cand_dyn and cau_ok and (tot_val_bytes <= 0 or arm_bpb[3] <= arm_bpb[2] - 0.00005):
        chosen_dyn_cfg = best_dyn_cfg
        status = f"stacked_dyn_ptr:{best_dyn_cfg.get('name', 'dyn')}"
    else:
        chosen_dyn_cfg = static_cfg
        if use_cand_dyn:
            # Re-align Phase B strictly on static LM so saved pointer.pt matches static inference
            head.load_state_dict(pre_phase_b_sd)
            _run_phase_b(head, use_dyn_lm=False, n_steps=n_phase_b)
            cau_diff = verify_stack_causality(model, ctok, device, T, static_cfg, head_fisher, head)
        status = "static_ptr" if cau_ok else f"fallback_static_cau:{cau_diff:.2e}"

    del fit_wins, val_wins, pre_phase_b_sd
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))

    cal_s = round(time.perf_counter() - t0, 2)
    info = {
        "status": status,
        "cal_s": cal_s,
        "causal_max_diff": float(cau_diff),
        "n_ptr_fit_docs": len(ptr_fit_local_idx),
        "n_cal_val_docs": len(cal_val_local_idx),
        "cal_val_bytes": int(round(tot_val_bytes)),
        "ablation_cal_val": {
            "trunk_static_bpb": round(arm_bpb[0], 6),
            "trunk_dyn_bpb": round(arm_bpb[1], 6),
            "static_plus_pointer_bpb": round(arm_bpb[2], 6),
            "dyn_plus_pointer_bpb": round(arm_bpb[3], 6),
            "pointer_gain_over_static": round(arm_bpb[0] - arm_bpb[2], 6),
            "dyn_gain_over_static": round(arm_bpb[0] - arm_bpb[1], 6),
            "stacked_gain_over_static": round(arm_bpb[0] - arm_bpb[3], 6),
            "dyn_gain_on_top_of_pointer": round(arm_bpb[2] - arm_bpb[3], 6),
        },
        "fit_dyn_cand_scores": cand_scores,
    }
    if rank == 0:
        print(f"[stack_cal] status={status} cal_s={cal_s}s cau={cau_diff:.2e} ablation={info['ablation_cal_val']}", flush=True)
    return head, chosen_dyn_cfg, info
