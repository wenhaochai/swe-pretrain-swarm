"""Strictly in-clock 8-GPU parallel cascade calibration (`3TS DynEval` -> `SessionPointer` -> `RenderedCopy`)
evaluated on full `tool_args` spans of unseen-repository `/data/train` holdout sessions.
"""
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import pointer as P
import rendercopy as R
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans


def _fit_pointer_head(
    model,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs: np.ndarray,
    tagger,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    holdout_set: set,
    seq_len: int,
    n_steps: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
):
    dim = int(model.c["hidden"])
    head = P.SessionPointer(dim, *P.tables(ctok, tagger.canon_lut)).to(device)
    if use_ddp and world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.0022, weight_decay=0.005, fused=(device.type == "cuda")
    )
    eos_id = int(ctok.eos_id)
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_tok is None else int(et_tok)
    en_tok = ctok.token_to_id("<tool_call>")
    ex_tok = ctok.token_to_id("</tool_call>")
    en = -1 if en_tok is None else int(en_tok)
    ex = -1 if ex_tok is None else int(ex_tok)

    all_docs = [i for i in range(len(offs)) if i not in holdout_set and (int(offs[i, 1]) - int(offs[i, 0])) >= 8]
    if not all_docs:
        all_docs = [i for i in range(len(offs)) if (int(offs[i, 1]) - int(offs[i, 0])) >= 2]
    if not all_docs:
        return head.eval()
    train_docs = np.asarray(all_docs, dtype=np.int64)
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    W_lm = model.lm_head.weight.detach()

    head.train()
    for it in range(int(n_steps)):
        T_cur = min(int(seq_len), 16384) if (it < n_steps // 2 and seq_len >= 16384) else int(seq_len)
        doc = int(rng.choice(train_docs))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        span = hi - lo
        if span > T_cur:
            lo += int(rng.integers(0, span - T_cur + 1))
            hi = lo + T_cur
        ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
        if len(ids_np) < 2:
            continue
        tags_np = np.asarray(cats[lo + 1:hi], dtype=np.uint8)
        qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
        if len(qi) == 0:
            qi = np.flatnonzero(tags_np == 5)
        if len(qi) == 0:
            qi = np.arange(len(ids_np) - 1, dtype=np.int64)

        ids = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
            cos = rope_cos.index_select(0, pos)
            sin = rope_sin.index_select(0, pos)
            lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(ids, cos, sin, dk, cu, len(ids), log_pos=lp, sink_local=sl).detach()
            if en >= 0 and ex >= 0:
                cpos = P.call_positions(ids, en, ex, et, eos_id=eos_id)
                if cpos.numel() > 0:
                    cpos_np = cpos.cpu().numpy()
                    cpos_np = cpos_np[cpos_np < len(ids_np) - 1]
                    inter = np.intersect1d(qi, cpos_np, assume_unique=False)
                    if len(inter) > 0:
                        qi = inter

        W_dt = W_lm.to(h.dtype)
        if it == int(n_steps * 0.72):
            optim.param_groups[0]["lr"] = 0.0007

        n_rounds = 1 if n_steps <= 8 else 3
        for _ in range(n_rounds):
            k_s = min(192, max(16, len(qi)))
            sel_np = rng.choice(qi, size=k_s, replace=(len(qi) < k_s))
            ix = torch.from_numpy(np.asarray(sel_np, dtype=np.int64)).to(device=device, dtype=torch.long)
            lm = (h.index_select(0, ix) @ W_dt.T).float()
            tgt = ids.index_select(0, ix + 1)
            with torch.enable_grad():
                state = head.prepare(ids, h, doc_keep=dk)
                nll, _ = head(ids, h, ix, lm, state, target=tgt)
                loss = nll.mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
            if use_ddp and world > 1:
                flat_g = torch.cat([p.grad.reshape(-1) for p in head.parameters()])
                dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
                off_g = 0
                for p in head.parameters():
                    nm = p.numel()
                    p.grad.copy_(flat_g[off_g:off_g + nm].view_as(p))
                    off_g += nm
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()

    return head.eval()


def fit_and_calibrate_cascade(
    model,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs: np.ndarray,
    tagger,
    head_fisher: torch.Tensor,
    holdout_docs: list,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    out_dir: str,
    use_dyn: bool = True,
    use_pointer: bool = True,
    use_rendercopy: bool = True,
    pointer_steps: int = 160,
    smoke_mode: bool = False,
    force_experts: bool = False,
):
    """Single-pass cached holdout calibration for `3TS DynEval` + `SessionPointer` + `RenderedCopy`."""
    t0 = time.perf_counter()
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
    n_docs = len(holdout_texts)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    ln2 = math.log(2.0)

    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    eot_id_h = int(w_helper.eot_id)
    en_tok = ctok.token_to_id("<tool_call>")
    ex_tok = ctok.token_to_id("</tool_call>")
    en_tc = -1 if en_tok is None else int(en_tok)
    ex_tc = -1 if ex_tok is None else int(ex_tok)
    Wh0 = model.lm_head.weight.detach().float()

    # 1. Cache `h_static` + `R.candidates` ONCE per unseen-repo holdout window across all ranks
    my_docs = list(range(rank, n_docs, world))
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    cached_windows = []
    with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > max(24576, seq_len * 8):
                text = text[:max(24576, seq_len * 8)]
            ids_list = w_helper.tokenize(text)
            n_tok = len(ids_list)
            if n_tok < 2:
                continue
            offs_list = w_helper.token_offsets(text)
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            a_spans = tool_args_spans(text, tc_sp)
            a_bytes = span_bytes(text, a_spans)
            if a_bytes <= 0 or not offs_list:
                continue
            offs_np = np.asarray(offs_list, dtype=np.int64).reshape(-1, 2)
            a_mask = model_output_mask(text, offs_np, a_spans)
            doc_bytes[d_idx] = float(a_bytes)

            S = max(1, seq_len // 2)
            lo, prev = 0, 0
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids = ids_list[lo:hi]
                T_w = len(win_ids)
                if T_w > sf:
                    arg_rel = np.flatnonzero(a_mask[lo + sf:hi])
                    if len(arg_rel) > 0:
                        arg_idx_np = (arg_rel + (sf - 1)).astype(np.int64)
                        ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                        cos_r = rope_cos.index_select(0, pos_r)
                        sin_r = rope_sin.index_select(0, pos_r)
                        ids_1d = ids_2d.reshape(-1)
                        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                        h_static = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                            log_pos=lp_r, sink_local=sink_r,
                        ).detach()
                        w_np, reset_np = M.compute_causal_role_and_reset(win_ids, w_helper._role_tbl)
                        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                        arg_idx_t = torch.from_numpy(arg_idx_np).to(device=device, dtype=torch.long)
                        if use_rendercopy:
                            rc_p, rc_c, rc_f = R.candidates(win_ids, ctok, eos_id=eos_id)
                            if len(rc_p) > 0:
                                keep_rc = np.isin(rc_p, arg_idx_np)
                                rc_p, rc_c, rc_f = rc_p[keep_rc], rc_c[keep_rc], rc_f[keep_rc]
                        else:
                            rc_p = np.zeros(0, dtype=np.int64)
                            rc_c = np.zeros((0, R.K), dtype=np.int64)
                            rc_f = np.zeros((0, R.K, R.NF), dtype=np.float32)
                        cached_windows.append({
                            "d_idx": d_idx,
                            "win_ids": win_ids,
                            "ids_1d": ids_1d,
                            "dk_r": dk_r,
                            "arg_idx_np": arg_idx_np,
                            "arg_idx_t": arg_idx_t,
                            "h_static": h_static,
                            "w_tgt": w_tgt,
                            "w_np": w_np,
                            "reset_np": reset_np,
                            "rc_p": rc_p,
                            "rc_c": rc_c,
                            "rc_f": rc_f,
                        })
                if hi == n_tok:
                    break
                prev = hi
                lo += S

    if use_ddp:
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
    valid_d = doc_bytes > 0
    n_valid_docs = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid_docs == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    # 2. Calibrate 3TS Fisher-Preconditioned Krause-RMS + Bijective-Conjugate Dynamic Evaluation
    dyn_candidates = [static_cfg]
    if use_dyn:
        full_cands = [
            {"name": "2ts_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_128_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.22, "eta_fast": 0.24, "eta_slow": 0.10, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_128_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_128_mid_tilt", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 0.72, "r0_pow": 0.90},
            {"name": "3ts_128_mid_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90},
        ]
        dyn_candidates.extend(full_cands[3:5] if smoke_mode else full_cands)

    n_cand = len(dyn_candidates)
    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    with torch.no_grad():
        for c_idx, c_cfg in enumerate(dyn_candidates):
            for w in cached_windows:
                ids_1d = w["ids_1d"]
                arg_t = w["arg_idx_t"]
                logits_w = M.dyn_logits_from_h_static(
                    Wh0, w["h_static"], ids_1d, w["w_tgt"], w["w_np"], w["reset_np"],
                    head_fisher, c_cfg, bij_lut=w_helper._bij_lut,
                )
                nll_b = F.cross_entropy(
                    logits_w.index_select(0, arg_t), ids_1d.index_select(0, arg_t + 1), reduction="sum"
                ) / ln2
                doc_bits[c_idx, w["d_idx"]] += float(nll_b.double().item())

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    static_bpb = float(cand_bpb[0])
    best_c_idx = int(np.argmin(cand_bpb))
    if force_experts and n_cand > 1 and best_c_idx == 0:
        best_c_idx = 1
    if best_c_idx > 0:
        wins = int((doc_bits[best_c_idx, valid_d] < doc_bits[0, valid_d] - 1e-6).sum().item())
        need_wins = 0 if force_experts else max(1, int(math.ceil(0.55 * n_valid_docs)))
        if (static_bpb - float(cand_bpb[best_c_idx]) < 1e-4 or wins < need_wins) and not force_experts:
            best_c_idx = 0

    best_cfg = dict(dyn_candidates[best_c_idx])
    cur_bpb = float(cand_bpb[best_c_idx])

    # Materialize current best logits per cached window (only at `arg_idx_t` or full if pointer/rendercopy needs rows)
    with torch.no_grad():
        for w in cached_windows:
            w["logits"] = M.dyn_logits_from_h_static(
                Wh0, w["h_static"], w["ids_1d"], w["w_tgt"], w["w_np"], w["reset_np"],
                head_fisher, best_cfg, bij_lut=w_helper._bij_lut,
            )

    # 3. Fit Causal SessionPointer on non-holdout `/data/train` and gate on unseen-repo holdout BPB
    t_ptr0 = time.perf_counter()
    ptr_bpb = cur_bpb
    keep_pointer = False
    ptr_head = None
    if use_pointer and int(pointer_steps) > 0:
        eff_p_steps = 4 if smoke_mode else int(pointer_steps)
        ptr_head = _fit_pointer_head(
            model, ctok, toks, cats, offs, tagger, rope_cos, rope_sin,
            set(holdout_docs), seq_len, eff_p_steps, device, rank, world, use_ddp, seed,
        )
        ptr_doc_bits = torch.zeros((n_docs,), dtype=torch.float64, device=device)
        with torch.no_grad():
            for w in cached_windows:
                ids_1d = w["ids_1d"]
                arg_t = w["arg_idx_t"]
                lg = w["logits"]
                if en_tc >= 0 and ex_tc >= 0:
                    cpos = P.call_positions(ids_1d, en_tc, ex_tc, eot_id_h, eos_id=eos_id)
                else:
                    cpos = arg_t
                if cpos.numel() > 0:
                    in_call_mask = torch.isin(arg_t, cpos)
                    q_eval = arg_t[in_call_mask]
                    q_other = arg_t[~in_call_mask]
                else:
                    q_eval = torch.zeros(0, dtype=torch.long, device=device)
                    q_other = arg_t

                bits_sum = 0.0
                if q_other.numel() > 0:
                    bits_sum += float(
                        (F.cross_entropy(lg.index_select(0, q_other), ids_1d.index_select(0, q_other + 1), reduction="sum") / ln2)
                        .double().item()
                    )
                if q_eval.numel() > 0:
                    state = ptr_head.prepare(ids_1d, w["h_static"], doc_keep=w["dk_r"])
                    ptr_rows = []
                    for i0 in range(0, int(q_eval.numel()), 384):
                        sl_q = q_eval[i0:i0 + 384]
                        ptr_rows.append(ptr_head(ids_1d, w["h_static"], sl_q, lg.index_select(0, sl_q), state))
                    lg_ptr_q = torch.cat(ptr_rows, dim=0)
                    w["_ptr_q"] = (q_eval, lg_ptr_q)
                    bits_sum += float(
                        (F.cross_entropy(lg_ptr_q, ids_1d.index_select(0, q_eval + 1), reduction="sum") / ln2)
                        .double().item()
                    )
                else:
                    w["_ptr_q"] = None
                ptr_doc_bits[w["d_idx"]] += bits_sum

        if use_ddp:
            dist.all_reduce(ptr_doc_bits, op=dist.ReduceOp.SUM)
        ptr_bpb = float((ptr_doc_bits[valid_d].sum() / total_bytes).item())
        ptr_wins = int((ptr_doc_bits[valid_d] < doc_bits[best_c_idx, valid_d] - 1e-6).sum().item())
        need_ptr_wins = 0 if force_experts else max(1, int(math.ceil(0.50 * n_valid_docs)))
        if force_experts or (ptr_bpb < cur_bpb - 1e-4 and ptr_wins >= need_ptr_wins):
            keep_pointer = True
            cur_bpb = ptr_bpb
            for w in cached_windows:
                pq = w.pop("_ptr_q", None)
                if pq is not None:
                    q_eval, lg_ptr_q = pq
                    w["logits"][q_eval] = lg_ptr_q
            if rank == 0:
                os.makedirs(out_dir, exist_ok=True)
                torch.save(ptr_head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        else:
            for w in cached_windows:
                w.pop("_ptr_q", None)
            ptr_p = os.path.join(out_dir, "pointer.pt")
            if rank == 0 and os.path.isfile(ptr_p):
                os.remove(ptr_p)
    best_cfg["use_pointer"] = bool(keep_pointer)
    t_ptr_s = time.perf_counter() - t_ptr0

    # 4. Fit IntPacked RenderedCopy (`Bonus`) on residual `(DynEval + SessionPointer)` logits via 5-fold OOF validation
    t_rc0 = time.perf_counter()
    rc_oof_gain_bpb = 0.0
    keep_rc = False
    if use_rendercopy:
        local_rows = []
        with torch.no_grad():
            for w in cached_windows:
                p_np, c_np, f_np = w["rc_p"], w["rc_c"], w["rc_f"]
                if len(p_np) == 0:
                    continue
                ids_1d = w["ids_1d"]
                lg = w["logits"]
                for i0 in range(0, len(p_np), 512):
                    z = torch.as_tensor(p_np[i0:i0 + 512], dtype=torch.long, device=device)
                    ck = torch.as_tensor(c_np[i0:i0 + 512], dtype=torch.long, device=device)
                    fk = torch.as_tensor(f_np[i0:i0 + 512], dtype=torch.float32, device=device)
                    lg_z = lg.index_select(0, z)
                    g_enr, lse, _ = R.enrich(lg_z, ck, fk)
                    tgt = ids_1d.index_select(0, z + 1).unsqueeze(1)
                    ll = lg_z.gather(1, tgt) - lse
                    hit = (ck == tgt) & (fk[:, :, 0] != 0)
                    d_col = torch.full((z.shape[0],), int(w["d_idx"]), dtype=torch.int32)
                    local_rows.append((g_enr.cpu(), ll.cpu(), hit.cpu(), d_col))

        for w in cached_windows:
            w.pop("logits", None)
            w.pop("h_static", None)
        cached_windows.clear()

        if local_rows:
            loc_pack = tuple(torch.cat(v, dim=0) for v in zip(*local_rows))
        else:
            loc_pack = None

        all_packs = [None] * world
        if use_ddp and world > 1:
            dist.all_gather_object(all_packs, loc_pack)
        else:
            all_packs = [loc_pack]

        if rank == 0:
            non_empty = [pk for pk in all_packs if pk is not None and len(pk[0]) > 0]
            if non_empty:
                g_all, ll_all, hit_all, d_all = (torch.cat(v, dim=0).to(device) for v in zip(*non_empty))
                n_pos = int(g_all.shape[0])
                uniq_d = torch.unique(d_all)
                n_folds = min(5, int(uniq_d.numel()))

                def _rc_cost(net_m, feat_t, ll_t, hit_t):
                    b = net_m(feat_t)
                    return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                        (torch.exp((b - ll_t).clamp(max=50.0)) * hit_t).sum(1)
                    )

                def _fit_bonus_subset(feat_tr, ll_tr, hit_tr, n_it: int, rng_seed: int):
                    torch.manual_seed(int(rng_seed))
                    net_m = R.Bonus().to(device)
                    opt_b = torch.optim.AdamW(net_m.parameters(), lr=0.007)
                    bs = min(512, max(16, int(feat_tr.shape[0])))
                    with torch.enable_grad():
                        for _ in range(int(n_it)):
                            ind = torch.randint(int(feat_tr.shape[0]), (bs,), device=device)
                            loss_b = _rc_cost(net_m, feat_tr[ind], ll_tr[ind], hit_tr[ind]).mean()
                            opt_b.zero_grad(set_to_none=True)
                            loss_b.backward()
                            opt_b.step()
                    return net_m.eval()

                oof_gain_nats = 0.0
                if n_folds >= 2 and n_pos >= 32:
                    fold_ids = d_all.remainder(n_folds)
                    n_cv_it = 40 if smoke_mode else 260
                    for f_i in range(n_folds):
                        val_m = fold_ids == f_i
                        tr_m = ~val_m
                        if int(tr_m.sum().item()) < 8 or int(val_m.sum().item()) < 1:
                            continue
                        net_f = _fit_bonus_subset(g_all[tr_m], ll_all[tr_m], hit_all[tr_m], n_cv_it, 91453 + seed + f_i)
                        with torch.no_grad():
                            gv, llv, hv = g_all[val_m], ll_all[val_m], hit_all[val_m]
                            for j0 in range(0, int(gv.shape[0]), 1024):
                                oof_gain_nats -= float(
                                    _rc_cost(net_f, gv[j0:j0 + 1024], llv[j0:j0 + 1024], hv[j0:j0 + 1024]).sum().item()
                                )
                    rc_oof_gain_bpb = oof_gain_nats / max(1e-9, total_bytes * ln2)
                elif force_experts and n_pos >= 2:
                    rc_oof_gain_bpb = 1e-3

                if force_experts or rc_oof_gain_bpb > 1e-4:
                    n_full_it = 50 if smoke_mode else 340
                    net_full = _fit_bonus_subset(g_all, ll_all, hit_all, n_full_it, 91453 + seed)
                    best_cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net_full.state_dict().items()}
                    keep_rc = True
    else:
        cached_windows.clear()

    t_rc_s = time.perf_counter() - t_rc0
    cal_info = {
        "status": "ok",
        "n_valid_docs": n_valid_docs,
        "total_arg_bytes": int(round(total_bytes)),
        "static_bpb": round(static_bpb, 6),
        "dyn_selected": best_cfg["name"],
        "dyn_bpb": round(float(cand_bpb[best_c_idx]), 6),
        "pointer_kept": bool(keep_pointer),
        "pointer_bpb": round(ptr_bpb, 6),
        "rendercopy_kept": bool(keep_rc),
        "rendercopy_oof_gain_bpb": round(rc_oof_gain_bpb, 6),
        "final_est_holdout_bpb": round(cur_bpb - (rc_oof_gain_bpb if keep_rc else 0.0), 6),
        "ptr_s": round(t_ptr_s, 2),
        "rc_s": round(t_rc_s, 2),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    sync_pkg = [best_cfg, cal_info]
    if use_ddp and world > 1:
        dist.broadcast_object_list(sync_pkg, src=0)
    best_cfg, cal_info = sync_pkg[0], sync_pkg[1]
    if rank == 0:
        print(f"[cascade_cal] {cal_info}", flush=True)
    return best_cfg, cal_info
