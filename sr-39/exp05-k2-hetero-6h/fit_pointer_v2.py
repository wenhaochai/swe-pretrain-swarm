"""Distributed training + holdout validation + causality gating for SessionPointerV2.

Fits SessionPointerV2 directly on top of the calibrated Dynamic Evaluation logits
(`dyn_logits_last_mlp_and_head` or `dyn_logits_from_h_static`), ensuring zero
distribution shift between DynEval and Pointer stacking.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
from pointer_v2 import SessionPointerV2, tables_v2, causal_region_tags


def _compute_base_h_and_logits(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    ids_list: list,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    role_tbl: dict,
    bij_lut,
    head_fisher,
    dyn_cfg: dict,
    eos_id: int,
    eot_id: int,
):
    """Run MHGAU trunk + calibrated Head DynEval (if active) strictly causally.
    Returns `(h_for_ptr [T, D], base_logits [T, V] fp32)`.
    """
    dev = ids_1d.device
    T = ids_1d.shape[0]
    ids_2d = ids_1d.unsqueeze(0)
    cu, mx, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    cos = rope_cos.index_select(0, pos_ids)
    sin = rope_sin.index_select(0, pos_ids)
    lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sm = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

    eta_sum = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("eta_mlp", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
    )
    use_dyn = bool(dyn_cfg.get("enabled", False)) and eta_sum > 0.0 and T > int(dyn_cfg.get("chunk", 128))
    use_joint_mlp = (
        use_dyn
        and float(dyn_cfg.get("eta_mlp", 0.0)) > 0.0
        and len(model.layers) > 0
        and model.layers[-1].mlp_dim > 0
    )

    with torch.no_grad():
        Wh0 = model.lm_head.weight.detach().float()
        if use_joint_mlp:
            x_mid, h_mlp = model.hidden(
                ids_1d, cos, sin, dk, cu, max(1, mx),
                log_pos=lp, sink_local=sm, return_before_last_mlp=True,
            )
            w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
            w_np, reset_np = M.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think_ident)
            w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
            h_adapt, out = M.dyn_logits_last_swiglu_and_head(
                model, x_mid, h_mlp, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg,
                bij_lut=bij_lut, return_h=True,
            )
            return h_adapt.detach(), out.detach()

        h = model.hidden(ids_1d, cos, sin, dk, cu, max(1, mx), log_pos=lp, sink_local=sm).detach()
        if not use_dyn:
            out = torch.empty((T, Wh0.shape[0]), dtype=torch.float32, device=dev)
            for i in range(0, T, 4096):
                out[i : i + 4096] = F.linear(h[i : i + 4096].float(), Wh0)
            return h, out

        w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
        w_np, reset_np = M.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think_ident)
        w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
        out = M.dyn_logits_from_h_static(
            Wh0, h, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut,
        )
        return h, out.detach()


def fit_pointer_v2(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs,
    canon_lut,
    dyn_cfg: dict,
    head_fisher,
    rank: int,
    world: int,
    seed: int,
    holdout_docs: list,
    out_dir: str,
    n_iters: int = 192,
    k_dim: int = 128,
    cal_docs: list = None,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))

    keys_lut, em_lut = tables_v2(ctok, canon_lut)
    head = SessionPointerV2(dim, keys_lut, em_lut, k_dim=k_dim).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    lr_max = 2.5e-3
    lr_min = 2.5e-4
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=5e-3, fused=(device.type == "cuda"))
    rope_cos, rope_sin = M.rope_tables(T + 4, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)

    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    if eot_id < 0:
        eot_id = int(role_tbl.get("eot_id", -1))
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

    tc_en = ctok.token_to_id("<tool_call>")
    tc_ex = ctok.token_to_id("</tool_call>")
    tr_en = ctok.token_to_id("<tool_response>")
    tr_ex = ctok.token_to_id("</tool_response>")
    tc_en = -1 if tc_en is None else int(tc_en)
    tc_ex = -1 if tc_ex is None else int(tc_ex)
    tr_en = -1 if tr_en is None else int(tr_en)
    tr_ex = -1 if tr_ex is None else int(tr_ex)

    cal_docs_list = list(cal_docs) if cal_docs else []
    holdout_set = set(int(d) for d in holdout_docs) | set(int(d) for d in cal_docs_list)
    n_docs_tot = len(offs)
    train_docs = np.asarray([d for d in range(n_docs_tot) if d not in holdout_set], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(n_docs_tot, dtype=np.int64)
    rng = np.random.default_rng((int(seed), 9187, int(rank)))

    # 1. Stage A: Fit Q/K/V, controls, and mix on train_docs with base-logit softening
    #    (prevents mix-gate collapse on overconfident multi-epoch memorized train_docs,
    #    keeping full copy-retrieval gradients flowing into key/valkey/query/controls;
    #    Stage B then calibrates controls[-1] + mix on exact unscaled unseen holdout_cal).
    stage_a_temp = 1.40 if cal_docs_list else 1.15
    head.train()
    for it in range(int(n_iters)):
        # Cosine LR decay
        frac = float(it) / float(max(1, n_iters - 1))
        lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        optim.param_groups[0]["lr"] = lr_cur

        # Prefer documents containing real tool-arg tokens (cat 6 or 7)
        ids_np = qi = None
        for _try in range(8):
            doc = int(rng.choice(train_docs))
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > T:
                lo += int(rng.integers(0, hi - lo - T + 1))
                hi = lo + T
            if hi - lo < 4:
                continue
            tags = np.asarray(cats[lo + 1 : hi])
            cand_qi = np.flatnonzero((tags == 6) | (tags == 7))
            if len(cand_qi) >= 16 or _try == 7:
                ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
                qi = cand_qi
                break
        if ids_np is None:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
            ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
            tags = np.asarray(cats[lo + 1 : hi])
            qi = np.flatnonzero((tags == 6) | (tags == 7))
        ids_list = ids_np.tolist()
        ids = torch.from_numpy(ids_np).to(device)
        if len(qi) < 4:
            qi = np.arange(max(1, len(ids) - 1), dtype=np.int64)

        h, base_logits = _compute_base_h_and_logits(
            model, ids, ids_list, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher, dyn_cfg, eos_id, eot_id,
        )
        _, src_kind, doc_id = causal_region_tags(ids, tc_en, tc_ex, tr_en, tr_ex, eot_id, eos_id)

        for _ in range(3):
            q_sz = min(192, max(16, len(qi)))
            ix_np = rng.choice(qi, size=q_sz, replace=(len(qi) < q_sz))
            ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
            lm_sub = base_logits.index_select(0, ix)
            if stage_a_temp != 1.0:
                lm_sub = lm_sub / stage_a_temp
            tgt = ids.index_select(0, ix + 1)
            state = head.prepare(ids, h, src_kind, doc_id)
            nll, base_nll = head(ids, h, ix, lm_sub, state, target=tgt)
            loss = nll.mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if world > 1:
                grad = torch.cat([
                    p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype)
                    for p in head.parameters()
                ])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                offset = 0
                for p in head.parameters():
                    n_p = p.numel()
                    g_sl = grad[offset : offset + n_p].view_as(p)
                    if p.grad is None:
                        p.grad = g_sl.clone()
                    else:
                        p.grad.copy_(g_sl)
                    offset += n_p
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()

        if it % 48 == 0 and rank == 0:
            print(
                f"[pointer_v2] it={it:3d}/{n_iters} lr={lr_cur:.5f} "
                f"nll={nll.detach().mean().item():.4f} base={base_nll.detach().mean().item():.4f}",
                flush=True,
            )

    # 2. Prepare untouched holdout validation windows (LPT-sharded across ranks)
    ln2 = math.log(2.0)
    pb_lens = ctok.pb_lens
    S = max(1, T // 2)

    def _collect_windows(doc_list):
        wins = []
        for doc in doc_list:
            lo_d, hi_d = int(offs[doc, 0]), int(offs[doc, 1])
            n_doc = hi_d - lo_d
            if n_doc < 4:
                continue
            lo, prev, n_win_doc = 0, 0, 0
            while lo < n_doc and n_win_doc < 4:
                hi = min(lo + T, n_doc)
                sf = max(1, prev - lo)
                w_lo, w_hi = lo_d + lo, lo_d + hi
                tags_w = np.asarray(cats[w_lo:w_hi])
                arg_mask = (tags_w == 6) | (tags_w == 7)
                if (hi - lo) > sf and bool(arg_mask[sf:].any()):
                    wins.append((w_lo, w_hi, sf))
                    n_win_doc += 1
                if hi == n_doc:
                    break
                prev = hi
                lo += S
        wins.sort(key=lambda w: w[1] - w[0], reverse=True)
        r_loads = [0] * max(1, world)
        mine = []
        for w_item in wins:
            r_min = min(range(len(r_loads)), key=lambda r: r_loads[r])
            r_loads[r_min] += (w_item[1] - w_item[0])
            if r_min == rank:
                mine.append(w_item)
        return wins, mine

    _, my_val_windows = _collect_windows(holdout_docs)

    # Precompute base trunk + DynEval outputs once for holdout_val (reused for Stage A and Stage B eval)
    val_cache = []
    with torch.no_grad():
        for w_lo, w_hi, sf in my_val_windows:
            tags_w = np.asarray(cats[w_lo:w_hi])
            arg_mask = (tags_w == 6) | (tags_w == 7)
            ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            ids_list = ids_np.tolist()
            ids = torch.from_numpy(ids_np).to(device)
            h, base_logits = _compute_base_h_and_logits(
                model, ids, ids_list, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher, dyn_cfg, eos_id, eot_id,
            )
            call_pos, src_kind, doc_id = causal_region_tags(ids, tc_en, tc_ex, tr_en, tr_ex, eot_id, eos_id)
            w_len = w_hi - w_lo
            sel_np = arg_mask[sf:w_len]
            sel = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
            tgt = ids[sf:w_len]
            base_bits = F.cross_entropy(base_logits[sf - 1 : w_len - 1], tgt, reduction="none") / ln2
            base_bits_sum = float(base_bits[sel].double().sum().item())
            n_tok_w = float(sel.sum().item())
            n_bytes_w = float(pb_lens[ids_np[sf:w_len][sel_np]].sum())
            # Keep only call_pos slices of base_logits to keep VRAM small, plus base_bits_sum
            if call_pos.numel() > 0:
                base_call_logits = base_logits.index_select(0, call_pos)
            else:
                base_call_logits = None
            # For arg positions that are NOT in call_pos, ptr_bits == base_bits identically
            in_call_mask = torch.zeros(w_len, dtype=torch.bool, device=device)
            if call_pos.numel() > 0:
                in_call_mask[call_pos] = True
            # Score positions are pred indices `sf-1 .. w_len-2` predicting `sf .. w_len-1`
            pred_idx = torch.arange(sf - 1, w_len - 1, device=device, dtype=torch.long)
            score_sel_pred = pred_idx[sel]
            score_sel_tgt = tgt[sel]
            score_in_call = in_call_mask[score_sel_pred]
            non_call_base_bits_sum = float(base_bits[sel][~score_in_call].double().sum().item())
            # Map score_sel_pred[score_in_call] into call_pos indices
            call_pred_pos = score_sel_pred[score_in_call]
            call_pred_tgt = score_sel_tgt[score_in_call]
            if call_pred_pos.numel() > 0:
                call_base_for_score = base_logits.index_select(0, call_pred_pos)
            else:
                call_base_for_score = None
            val_cache.append((
                ids, h.to(torch.bfloat16) if device.type == "cuda" else h,
                src_kind, doc_id,
                call_pred_pos, call_pred_tgt, call_base_for_score,
                non_call_base_bits_sum, base_bits_sum, n_tok_w, n_bytes_w,
            ))
            del base_logits, base_call_logits

    def _eval_head_on_val():
        head.eval()
        st = torch.zeros(4, dtype=torch.float64, device=device)
        with torch.no_grad():
            for (
                ids, h_c, src_kind, doc_id,
                call_pred_pos, call_pred_tgt, call_base_for_score,
                non_call_bits_sum, base_bits_sum, n_tok_w, n_bytes_w,
            ) in val_cache:
                ptr_bits_sum = non_call_bits_sum
                if call_pred_pos.numel() > 0:
                    state = head.prepare(ids, h_c, src_kind, doc_id)
                    n_cp = int(call_pred_pos.numel())
                    for off_i in range(0, n_cp, 128):
                        end_i = min(n_cp, off_i + 128)
                        ix = call_pred_pos[off_i:end_i]
                        tg = call_pred_tgt[off_i:end_i]
                        lm_s = call_base_for_score[off_i:end_i]
                        n = int(ix.numel())
                        if n < 128:
                            ix_p = F.pad(ix, (0, 128 - n))
                            lm_p = F.pad(lm_s, (0, 0, 0, 128 - n))
                            m = head(ids, h_c, ix_p, lm_p, state)[:n]
                        else:
                            m = head(ids, h_c, ix, lm_s, state)
                        ptr_bits_sum += float((F.cross_entropy(m, tg, reduction="none") / ln2).double().sum().item())
                st[0] += ptr_bits_sum
                st[1] += base_bits_sum
                st[2] += n_tok_w
                st[3] += n_bytes_w
        if world > 1:
            dist.all_reduce(st, op=dist.ReduceOp.SUM)
        pb_tot, bb_tot, nt_tot, nb_tot = st.tolist()
        return pb_tot / max(1.0, nb_tot), bb_tot / max(1.0, nb_tot), nt_tot, nb_tot

    pre_oos_bpb, base_bpb, n_tok_tot, n_bytes_tot = _eval_head_on_val()

    # 2b. Stage B: Frozen-Q/K OOS Gate Calibration on unseen cal_docs (disjoint from train & holdout_val)
    oos_used = False
    post_oos_bpb = pre_oos_bpb
    if cal_docs_list:
        all_cal_windows, my_cal_windows = _collect_windows(cal_docs_list)
        if all_cal_windows:
            if not my_cal_windows:
                my_cal_windows = [all_cal_windows[rank % len(all_cal_windows)]]
            cal_cache = []
            with torch.no_grad():
                for w_lo, w_hi, sf in my_cal_windows:
                    tags_w = np.asarray(cats[w_lo + 1 : w_hi])
                    qi_np = np.flatnonzero((tags_w == 6) | (tags_w == 7))
                    qi_np = qi_np[qi_np >= (sf - 1)]
                    if len(qi_np) < 2:
                        continue
                    ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                    ids_list = ids_np.tolist()
                    ids = torch.from_numpy(ids_np).to(device)
                    h, base_logits = _compute_base_h_and_logits(
                        model, ids, ids_list, rope_cos, rope_sin, role_tbl, bij_lut, head_fisher, dyn_cfg, eos_id, eot_id,
                    )
                    _, src_kind, doc_id = causal_region_tags(ids, tc_en, tc_ex, tr_en, tr_ex, eot_id, eos_id)
                    qi_t = torch.from_numpy(qi_np).to(device=device, dtype=torch.long)
                    lm_qi = base_logits.index_select(0, qi_t)
                    tgt_qi = ids.index_select(0, qi_t + 1)
                    cal_cache.append((
                        ids, h.to(torch.bfloat16) if device.type == "cuda" else h,
                        src_kind, doc_id, qi_t, lm_qi, tgt_qi,
                    ))
                    del base_logits

            has_cal_local = torch.tensor([1 if len(cal_cache) > 0 else 0], dtype=torch.int32, device=device)
            if world > 1:
                dist.all_reduce(has_cal_local, op=dist.ReduceOp.MIN)
            if int(has_cal_local.item()) > 0:
                pre_oos_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
                # Freeze Q/K projections & controls[0], calibrate ONLY controls[-1] + mix gate (~7K params) on unseen OOS docs
                for p in head.parameters():
                    p.requires_grad_(False)
                gate_params = list(head.controls[-1].parameters()) + list(head.mix.parameters())
                for p in gate_params:
                    p.requires_grad_(True)

                n_oos_iters = 6 if int(n_iters) <= 16 else 36
                oos_lr_max, oos_lr_min = 2.0e-3, 2.0e-4
                oos_opt = torch.optim.AdamW(gate_params, lr=oos_lr_max, weight_decay=0.03, fused=(device.type == "cuda"))
                head.train()
                for oit in range(n_oos_iters):
                    frac = float(oit) / float(max(1, n_oos_iters - 1))
                    lr_c = oos_lr_min + 0.5 * (oos_lr_max - oos_lr_min) * (1.0 + math.cos(math.pi * frac))
                    oos_opt.param_groups[0]["lr"] = lr_c
                    item = cal_cache[int(rng.integers(0, len(cal_cache)))]
                    ids_c, h_c, sk_c, did_c, qi_t, lm_qi, tgt_qi = item
                    n_q = int(qi_t.numel())
                    q_sz = min(256, max(16, n_q))
                    sub_np = rng.choice(n_q, size=q_sz, replace=(n_q < q_sz))
                    sub_t = torch.from_numpy(sub_np).to(device=device, dtype=torch.long)
                    ix = qi_t.index_select(0, sub_t)
                    lm_sub = lm_qi.index_select(0, sub_t)
                    tgt = tgt_qi.index_select(0, sub_t)
                    state = head.prepare(ids_c, h_c, sk_c, did_c)
                    nll, _ = head(ids_c, h_c, ix, lm_sub, state, target=tgt)
                    loss = nll.mean()
                    oos_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if world > 1:
                        grad = torch.cat([
                            p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype)
                            for p in gate_params
                        ])
                        dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                        offset = 0
                        for p in gate_params:
                            n_p = p.numel()
                            g_sl = grad[offset : offset + n_p].view_as(p)
                            if p.grad is None:
                                p.grad = g_sl.clone()
                            else:
                                p.grad.copy_(g_sl)
                            offset += n_p
                    torch.nn.utils.clip_grad_norm_(gate_params, 2.0)
                    oos_opt.step()

                for p in head.parameters():
                    p.requires_grad_(True)
                del oos_opt, cal_cache
                post_oos_bpb, _, _, _ = _eval_head_on_val()
                oos_use_t = torch.tensor([1 if (post_oos_bpb < pre_oos_bpb - 1e-5) else 0], dtype=torch.int32, device=device)
                if world > 1:
                    dist.broadcast(oos_use_t, src=0)
                if int(oos_use_t.item()) > 0:
                    oos_used = True
                else:
                    head.load_state_dict(pre_oos_sd)
                del pre_oos_sd

    del val_cache
    ptr_bpb = post_oos_bpb if oos_used else pre_oos_bpb
    gain_bpb = base_bpb - ptr_bpb

    # 3. Strict prefix-perturbation causality check on rank 0
    cau_diff = 0.0
    if rank == 0:
        w_chk = M._M(model, ctok, device, T, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer_v2=head)
        w_chk.eval()
        doc0 = int(holdout_docs[0]) if len(holdout_docs) > 0 else 0
        lo0, hi0 = int(offs[doc0, 0]), min(int(offs[doc0, 1]), int(offs[doc0, 0]) + min(T, 512))
        seq_np = np.asarray(toks[lo0:hi0], dtype=np.int64)
        if len(seq_np) >= 64:
            cut = len(seq_np) // 2
            a = torch.from_numpy(seq_np).unsqueeze(0).to(device)
            b = a.clone()
            b[0, cut:] = (b[0, cut:] + 17) % V
            la = w_chk.logits(a)[0, :cut]
            lb = w_chk.logits(b)[0, :cut]
            cau_diff = float((la - lb).abs().max().item())

    enabled = bool(n_bytes_tot > 0 and gain_bpb > 1e-4 and math.isfinite(cau_diff) and cau_diff <= 1e-4)
    if world > 1:
        en_t = torch.tensor([1 if enabled else 0], dtype=torch.int32, device=device)
        dist.broadcast(en_t, src=0)
        enabled = bool(en_t.item())

    if rank == 0 and enabled:
        torch.save(
            {
                "enabled": True,
                "dim": int(dim),
                "k_dim": int(k_dim),
                "keys_lut": keys_lut.cpu(),
                "em_lut": em_lut.cpu(),
                "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
            },
            os.path.join(out_dir, "pointer_v2.pt"),
        )

    info = {
        "enabled": enabled,
        "base_bpb": round(base_bpb, 6),
        "pre_oos_bpb": round(pre_oos_bpb, 6),
        "post_oos_bpb": round(post_oos_bpb, 6),
        "oos_used": bool(oos_used),
        "ptr_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "n_tokens": int(round(n_tok_tot)),
        "n_bytes": int(round(n_bytes_tot)),
        "causal_max_diff": float(cau_diff),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[pointer_v2 holdout] {info}", flush=True)
    return (head if enabled else None), info
