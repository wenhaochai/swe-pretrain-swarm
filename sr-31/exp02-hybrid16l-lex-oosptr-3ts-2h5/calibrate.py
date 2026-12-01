"""Unified Single-Pass Out-of-Sample Calibration on Unseen `--data/train` Singleton Repos (`holdout_docs`).

Jointly calibrates in strict composition order (longest-first window-sharded across all 8 GPUs):
  1. Non-Tilted (`gamma_neg=1.0, r0_pow=1.0`) 2TS/3TS Per-Row Spherical Krause-RMS `lm_head` DynEval
     (`chunk in {512, 256}`, `gamma_conj in {0.0, 0.14}`) WITH out-of-sample `MLMVPointer` active,
     double-gated on both `cal` (`2/3`) and `val` (`1/3`) splits + `causal_max_diff <= 1e-4`.
  2. `rendercopy.Bonus` trained on `cal` (`2/3`) on top of `(chosen_3ts + MLMVPointer)` and gated on `val` (`1/3`).
  3. Zero-Staleness Role-Weighted Post-Attn `SwiGLU[-1]` Krause TTA (`lr in {1.5e-4, 3.0e-4, 5.0e-4}`, `chunk=512`),
     evaluated across ALL cached holdout windows on top of `(chosen_3ts + static-h_ptr MLMVPointer + Bonus)`
     with zero extra trunk forwards, double-gated on `(cal, val)` + causality.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import rendercopy as R
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
from pointer import call_positions


def _verify_causality(model, ctok, device, seq_len: int, dyn_cfg: dict, head_fisher, pointer=None) -> float:
    c_dyn = max(64, int(dyn_cfg.get("chunk", 256))) if dyn_cfg.get("enabled", False) else 128
    c_swi = max(128, int(dyn_cfg.get("swiglu_tta_chunk", 512))) if float(dyn_cfg.get("swiglu_tta_lr", 0.0)) > 0.0 else 128
    c_max = max(c_dyn, c_swi)
    T_chk = min(int(seq_len), max(c_max * 2 + 137, 640))
    if T_chk <= min(c_dyn, c_swi) + 16:
        T_chk = min(int(seq_len), max(256, int(seq_len)))
    if T_chk < 32:
        return 0.0

    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    if pointer is not None:
        wrap.pointer = pointer

    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 32), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    if wrap.call_id >= 0 and T_chk > 160:
        x[0, (2 * T_chk) // 3] = int(wrap.call_id)
    cut = min(T_chk - 8, max(T_chk // 2 + 19, min(c_max + 29, T_chk - 8)))
    short_cut = max(16, min(cut - 4, min(c_dyn, c_swi) // 2 + 7))
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 32), (1, T_chk - cut), generator=g, dtype=torch.long)
    with torch.no_grad():
        lg_full = wrap.logits(x)
        lx = lg_full[:, :cut]
        ly = wrap.logits(y)[:, :cut]
        d_pert = float((lx - ly).abs().max().item())
        d_short = float((lg_full[:, :short_cut] - wrap.logits(x[:, :short_cut])).abs().max().item())
        d_mid = float((lx - wrap.logits(x[:, :cut])).abs().max().item())
        return max(d_pert, d_short, d_mid)


def _apply_pointer_on_positions(pointer, seq_1d, h_fin, ptr_state, call_ix, query_idx_t, raw_logits):
    """Exact replica of `_M.logits` pointer application restricted to `query_idx_t` (`[K]`)."""
    if pointer is None or call_ix.numel() == 0 or query_idx_t.numel() == 0:
        return raw_logits.index_select(0, query_idx_t)
    lg_q = raw_logits.index_select(0, query_idx_t).clone()
    in_call = torch.isin(query_idx_t, call_ix)
    if not bool(in_call.any().item()):
        return lg_q
    rel_pos = torch.nonzero(in_call, as_tuple=False).reshape(-1)
    q_call = query_idx_t.index_select(0, rel_pos)
    for sp_rel, sp_q in zip(rel_pos.split(256), q_call.split(256)):
        lm_sub = lg_q.index_select(0, sp_rel)
        lg_q[sp_rel] = pointer(seq_1d, h_fin, sp_q, lm_sub, ptr_state)
    return lg_q


def calibrate_dynamic_eval(
    model,
    ctok,
    head_fisher,
    holdout_texts,
    seq_len: int,
    dyn_chunk: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    pointer=None,
    enable_swiglu_tta: bool = False,
):
    t0 = time.perf_counter()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if prev_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _calibrate_dynamic_eval_impl(
            model, ctok, head_fisher, holdout_texts, seq_len, dyn_chunk,
            device, rank, world, use_ddp, smoke_mode, pointer, enable_swiglu_tta, t0,
        )
    finally:
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _calibrate_dynamic_eval_impl(
    model,
    ctok,
    head_fisher,
    holdout_texts,
    seq_len: int,
    dyn_chunk: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool,
    pointer,
    enable_swiglu_tta: bool,
    t0: float,
):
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
        "swiglu_tta_lr": 0.0,
        "swiglu_tta_chunk": 512,
    }
    if len(holdout_texts) == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    # Strictly Non-Tilted (`gamma_neg=1.0, r0_pow=1.0`) 2TS/3TS Spherical Krause-RMS candidates (`sr-38/exp02`)
    candidates = [
        static_cfg,
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.14, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.22, "eta_fast": 0.26, "eta_slow": 0.11, "dec_ultra": 0.45, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.28, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.48, "dec_fast": 0.15, "dec_slow": 0.012, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.28, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.48, "dec_fast": 0.15, "dec_slow": 0.012, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.20, "eta_fast": 0.24, "eta_slow": 0.10, "dec_ultra": 0.38, "dec_fast": 0.11, "dec_slow": 0.009, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if smoke_mode:
        c_sm = min(128, max(64, seq_len // 4))
        candidates = [
            static_cfg,
            dict(candidates[4], name="3ts_smoke_conj", chunk=c_sm),
        ]

    n_cand = len(candidates)
    hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=hf_dev)
    if pointer is not None:
        w_helper.pointer = pointer

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    eot_id_h = int(w_helper.eot_id)
    Wh0 = model.lm_head.weight.detach().float()
    ln2 = math.log(2.0)

    # 1. Longest-first window-sharded single-pass backbone + pointer state cache across all 8 GPUs (`KNOWN_FAILURES.md` #2)
    tot_bytes = np.zeros(2, dtype=np.float64)
    all_win_specs = []
    stride = max(1, seq_len // 2)
    for d, raw_txt in enumerate(holdout_texts):
        if not raw_txt:
            continue
        txt = raw_txt[: max(65536, seq_len * 24)] if (smoke_mode and len(raw_txt) > max(65536, seq_len * 24)) else raw_txt
        ids = ctok.encode(txt)
        if len(ids) < 8:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        s_bytes = float(span_bytes(txt, spans))
        if s_bytes <= 0:
            continue
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
        is_val = ((d % 3) == 0) if len(holdout_texts) >= 6 else ((d % 2) == 1)
        part = int(is_val)  # 2/3 cal (part=0), 1/3 unseen val (part=1)
        tot_bytes[part] += s_bytes

        prev = 0
        for lo in range(0, len(ids), stride):
            hi = min(lo + seq_len, len(ids))
            y = ids[lo:hi]
            idx = np.nonzero(mask[lo + 1 : hi])[0]
            idx = idx[idx + lo + 1 >= prev]
            prev = hi
            if len(idx) > 0:
                all_win_specs.append((len(y), d, lo, y, idx, part))
            if hi == len(ids):
                break

    all_win_specs.sort(key=lambda item: (-item[0], item[1], item[2]))
    my_win_specs = all_win_specs[rank::max(1, world)]

    can_swiglu = (
        bool(enable_swiglu_tta)
        and (not smoke_mode)
        and int(model.c.get("mlp_dim", 0)) > 0
        and model.layers[-1].mlp_dim > 0
        and len(holdout_texts) >= 12
    )
    eps_m = float(model.c["eps"])
    blk_last = model.layers[-1]
    cached_wins = []

    with torch.no_grad():
        for _, _, _, y, idx, part in my_win_specs:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            cu_r, mx_r, pos_r, dk_r = M.doc_boundaries_and_pos(y_t[None], eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (y_t == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            if can_swiglu:
                h_mid, x_mid, h_mlp = model.hidden(
                    y_t, cos_r, sin_r, dk_r, cu_r, max(1, mx_r),
                    log_pos=lp_r, sink_local=sink_r,
                    return_mid=True, return_pre_last_mlp=True,
                )
                dt_m = x_mid.dtype
                hm_f = h_mlp.float()
                g_st = F.linear(hm_f, blk_last.w_gate.weight.float())
                u_st = F.linear(hm_f, blk_last.w_up.weight.float())
                act_st = F.silu(g_st) * u_st
                om_st = F.linear(act_st, blk_last.w_down.weight.float()).to(dt_m)
                h_fin = M.rms_norm(
                    x_mid + M.rms_norm(om_st, blk_last.post_mlp_layernorm, eps_m),
                    model.norm, eps_m,
                )
                if pointer is not None:
                    ptr_state = pointer.prepare(y_t, h_fin, h_mid=h_mid, eos_id=eos_id)
                    call_ix = call_positions(y_t, w_helper.call_id, w_helper.end_call_id, w_helper.eot_id, eos_id)
                else:
                    ptr_state = None
                    call_ix = torch.empty(0, dtype=torch.long, device=device)
                del h_mid
            elif pointer is not None:
                h_mid, h_fin = model.hidden(
                    y_t, cos_r, sin_r, dk_r, cu_r, max(1, mx_r),
                    log_pos=lp_r, sink_local=sink_r, return_mid=True,
                )
                ptr_state = pointer.prepare(y_t, h_fin, h_mid=h_mid, eos_id=eos_id)
                call_ix = call_positions(y_t, w_helper.call_id, w_helper.end_call_id, w_helper.eot_id, eos_id)
                x_mid = h_mlp = None
                del h_mid
            else:
                h_fin = model.hidden(
                    y_t, cos_r, sin_r, dk_r, cu_r, max(1, mx_r),
                    log_pos=lp_r, sink_local=sink_r,
                )
                ptr_state = None
                call_ix = torch.empty(0, dtype=torch.long, device=device)
                x_mid = h_mlp = None

            w_np, reset_np = M.compute_causal_role_and_reset(y, w_helper._role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            cached_wins.append((y, y_t, idx, part, h_fin, x_mid, h_mlp, ptr_state, call_ix, w_tgt, w_np, reset_np))

    # 2. Evaluate all Non-Tilted 2TS/3TS candidates WITH `MLMVPointer` active on cached `h_fin` + `ptr_state`
    cand_nll = np.zeros((n_cand, 2), dtype=np.float64)
    with torch.no_grad():
        for c_i, c_cfg in enumerate(candidates):
            is_dyn = bool(c_cfg.get("enabled", False))
            for (y, y_t, idx, part, h_fin, _, _, ptr_state, call_ix, w_tgt, w_np, reset_np) in cached_wins:
                if is_dyn:
                    raw_lg = M.dyn_logits_from_h_static(
                        Wh0, h_fin, y_t, w_tgt, w_np, reset_np, hf_dev, c_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                else:
                    raw_lg = torch.empty((h_fin.shape[0], Wh0.shape[0]), dtype=torch.float32, device=device)
                    for i0 in range(0, h_fin.shape[0], 4096):
                        raw_lg[i0 : i0 + 4096] = F.linear(h_fin[i0 : i0 + 4096].float(), Wh0)
                z_all = torch.as_tensor(idx, dtype=torch.long, device=device)
                lg_eval = _apply_pointer_on_positions(pointer, y_t, h_fin, ptr_state, call_ix, z_all, raw_lg)
                cand_nll[c_i, part] += F.cross_entropy(lg_eval, y_t[z_all + 1], reduction="sum").item()
                del raw_lg, lg_eval

    if use_ddp:
        t_cand = torch.tensor(cand_nll, dtype=torch.float64, device=device)
        dist.all_reduce(t_cand, op=dist.ReduceOp.SUM)
        cand_nll_all = t_cand.cpu().numpy()
    else:
        cand_nll_all = cand_nll.copy()

    cal_bpb_arr = cand_nll_all[:, 0] / np.maximum(1.0, tot_bytes[0]) / ln2
    val_bpb_arr = cand_nll_all[:, 1] / np.maximum(1.0, tot_bytes[1]) / ln2

    best_dyn_idx = 0
    best_utility = 0.0
    for c_i in range(1, n_cand):
        cal_g = float(cal_bpb_arr[0] - cal_bpb_arr[c_i])
        val_g = float(val_bpb_arr[0] - val_bpb_arr[c_i])
        comb_g = float((cand_nll_all[0].sum() - cand_nll_all[c_i].sum()) / max(1.0, tot_bytes.sum()) / ln2)
        extra_s = 18.0 if int(candidates[c_i].get("chunk", 512)) >= 512 else 34.0
        util = comb_g - 2.5e-6 * extra_s
        if cal_g >= 0.00025 and val_g >= 0.00020 and util > best_utility:
            best_dyn_idx = c_i
            best_utility = util

    chosen_cfg = dict(static_cfg)
    dyn_cau_err = 0.0
    if smoke_mode:
        # Always verify causality of both 3TS and SwiGLU[-1] during smoke testing!
        c_sm = min(128, max(64, seq_len // 4))
        probe_cfg = dict(
            candidates[-1],
            swiglu_tta_lr=(2e-4 if int(model.c.get("mlp_dim", 0)) > 0 else 0.0),
            swiglu_tta_chunk=max(128, c_sm),
        )
        dyn_cau_err = _verify_causality(model, ctok, device, seq_len, probe_cfg, hf_dev, pointer=pointer)

    if best_dyn_idx > 0:
        cand_try = dict(candidates[best_dyn_idx], swiglu_tta_lr=0.0, swiglu_tta_chunk=512)
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
            if k_lr in cand_try and float(cand_try[k_lr]) > 0.0:
                cand_try[k_lr] = round(float(cand_try[k_lr]) * 0.94, 6)
        if rank == 0:
            err_0 = _verify_causality(model, ctok, device, seq_len, cand_try, hf_dev, pointer=pointer)
        else:
            err_0 = 0.0
        if use_ddp:
            t_err = torch.tensor([err_0], dtype=torch.float64, device=device)
            dist.broadcast(t_err, src=0)
            err_0 = float(t_err.item())
        dyn_cau_err = max(dyn_cau_err, err_0)
        if math.isfinite(err_0) and err_0 <= 1e-4:
            chosen_cfg = cand_try
        else:
            best_dyn_idx = 0

    # 3. Extract `rendercopy.Bonus` features on the EXACT `(chosen_cfg + MLMVPointer)` logits!
    samples = [[], []]
    use_chosen_dyn = bool(chosen_cfg.get("enabled", False))
    with torch.no_grad():
        for (y, y_t, idx, part, h_fin, _, _, ptr_state, call_ix, w_tgt, w_np, reset_np) in cached_wins:
            p, c, f = R.candidates(y, ctok)
            sel = np.isin(p, idx)
            p_s, c_s, f_s = p[sel], c[sel], f[sel]
            if len(p_s) == 0:
                continue
            if use_chosen_dyn:
                raw_lg = M.dyn_logits_from_h_static(
                    Wh0, h_fin, y_t, w_tgt, w_np, reset_np, hf_dev, chosen_cfg,
                    bij_lut=w_helper._bij_lut,
                )
            else:
                raw_lg = torch.empty((h_fin.shape[0], Wh0.shape[0]), dtype=torch.float32, device=device)
                for i0 in range(0, h_fin.shape[0], 4096):
                    raw_lg[i0 : i0 + 4096] = F.linear(h_fin[i0 : i0 + 4096].float(), Wh0)

            for i in range(0, len(p_s), 512):
                z = torch.as_tensor(p_s[i : i + 512], dtype=torch.long, device=device)
                ck = torch.as_tensor(c_s[i : i + 512], device=device)
                fk = torch.as_tensor(f_s[i : i + 512], device=device)
                lg = _apply_pointer_on_positions(pointer, y_t, h_fin, ptr_state, call_ix, z, raw_lg)
                g, lse, _ = R.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del raw_lg

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]))
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    info = {}
    if rank == 0:
        train_t = flatten([s[0] for s in allparts if s[0] is not None])
        val_t = flatten([s[1] for s in allparts if s[1] is not None])
        info = {
            "cal_docs": sum(i % 3 != 0 for i in range(len(holdout_texts))),
            "val_docs": sum(i % 3 == 0 for i in range(len(holdout_texts))),
            "n_wins": len(all_win_specs),
            "cal_pointer_bpb": round(float(cal_bpb_arr[0]), 6),
            "val_pointer_bpb": round(float(val_bpb_arr[0]), 6),
            "dyn_chosen": str(chosen_cfg.get("name", "static")),
            "dyn_cal_gain_bpb": round(float(cal_bpb_arr[0] - cal_bpb_arr[best_dyn_idx]), 6),
            "dyn_val_gain_bpb": round(float(val_bpb_arr[0] - val_bpb_arr[best_dyn_idx]), 6),
            "dyn_cand_val": {str(c.get("name", i)): round(float(val_bpb_arr[i]), 6) for i, c in enumerate(candidates)},
            "dyn_causal_err": round(float(dyn_cau_err), 8),
            "bonus_val_gain_bpb": 0.0,
            "swiglu_tta_gain_bpb": 0.0,
        }
        if train_t is not None and val_t is not None and len(train_t[0]) >= 16 and len(val_t[0]) >= 8:
            data = tuple(v.to(device) for v in train_t)
            valid = tuple(v.to(device) for v in val_t)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=1e-4)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_iters = 60 if smoke_mode else 400
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_iters):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i : i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            val_gain_bpb = float(gain / max(1.0, tot_bytes[1]) / ln2)
            info["bonus_val_gain_bpb"] = round(val_gain_bpb, 6)
            info["fit_positions"] = int(len(data[0]))
            info["val_positions"] = int(len(valid[0]))
            if val_gain_bpb > 0.00005:
                chosen_cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp:
        pkg = [chosen_cfg, info]
        dist.broadcast_object_list(pkg, src=0)
        chosen_cfg, info = pkg[0], pkg[1]

    # 4. Zero-extra-trunk-forward 8-GPU evaluation of `SwiGLU[-1]` TTA (`chunk=512`) across ALL `cached_wins`
    if can_swiglu:
        swi_chunk = 512
        bonus_mod = None
        if chosen_cfg.get("bonus"):
            bonus_mod = R.Bonus().to(device).eval()
            bonus_mod.load_state_dict({k: torch.as_tensor(v, device=device) for k, v in chosen_cfg["bonus"].items()})
        use_chosen_dyn = bool(chosen_cfg.get("enabled", False))
        dyn_c_sz = int(chosen_cfg.get("chunk", 256))
        def _eval_win_nll(y, y_t, idx, h_head, h_fin_ptr, ptr_state, call_ix, w_tgt, w_np, reset_np):
            if use_chosen_dyn:
                full_lg = M.dyn_logits_from_h_static(
                    Wh0, h_head, y_t, w_tgt, w_np, reset_np, hf_dev, chosen_cfg,
                    bij_lut=w_helper._bij_lut,
                )
            else:
                full_lg = torch.empty((h_head.shape[0], Wh0.shape[0]), dtype=torch.float32, device=device)
                for i0 in range(0, h_head.shape[0], 4096):
                    full_lg[i0 : i0 + 4096] = F.linear(h_head[i0 : i0 + 4096].float(), Wh0)
            z_all = torch.as_tensor(idx, dtype=torch.long, device=device)
            if bonus_mod is not None:
                if pointer is not None and call_ix.numel() > 0:
                    for ix_c in call_ix.split(256):
                        lm_c = full_lg.index_select(0, ix_c)
                        full_lg[ix_c] = pointer(y_t, h_fin_ptr, ix_c, lm_c, ptr_state)
                R.apply_bonus(y, ctok, full_lg, bonus_mod)
                lg_q = full_lg.index_select(0, z_all)
            else:
                lg_q = _apply_pointer_on_positions(pointer, y_t, h_fin_ptr, ptr_state, call_ix, z_all, full_lg)
            nll = F.cross_entropy(lg_q, y_t[z_all + 1], reduction="sum").item()
            del full_lg, lg_q
            return nll

        base_loc = np.zeros(2, dtype=np.float64)
        with torch.no_grad():
            for (y, y_t, idx, part, h_fin, _, _, ptr_state, call_ix, w_tgt, w_np, reset_np) in cached_wins:
                base_loc[part] += _eval_win_nll(y, y_t, idx, h_fin, h_fin, ptr_state, call_ix, w_tgt, w_np, reset_np)
        if use_ddp:
            t_b = torch.tensor(base_loc, dtype=torch.float64, device=device)
            dist.all_reduce(t_b, op=dist.ReduceOp.SUM)
            base_all = t_b.cpu().numpy()
        else:
            base_all = base_loc.copy()

        best_swi_lr = 0.0
        best_swi_util = 0.0
        for lr_cand in (1.5e-4, 3.0e-4, 5.0e-4):
            swi_loc = np.zeros(2, dtype=np.float64)
            with torch.no_grad():
                for (y, y_t, idx, part, h_fin, x_mid, h_mlp, ptr_state, call_ix, w_tgt, w_np, reset_np) in cached_wins:
                    h_tta = M._swiglu_tta_row(
                        x_mid, h_mlp, y_t, w_tgt, w_np, reset_np,
                        blk_last, model.norm, model.lm_head.weight,
                        eps_m, float(lr_cand), chunk=swi_chunk,
                    )
                    swi_loc[part] += _eval_win_nll(y, y_t, idx, h_tta, h_fin, ptr_state, call_ix, w_tgt, w_np, reset_np)
            if use_ddp:
                t_s = torch.tensor(swi_loc, dtype=torch.float64, device=device)
                dist.all_reduce(t_s, op=dist.ReduceOp.SUM)
                swi_all = t_s.cpu().numpy()
            else:
                swi_all = swi_loc.copy()

            if rank == 0:
                cal_gain = float((base_all[0] - swi_all[0]) / max(1.0, tot_bytes[0]) / ln2)
                val_gain = float((base_all[1] - swi_all[1]) / max(1.0, tot_bytes[1]) / ln2)
                comb_gain = float((base_all.sum() - swi_all.sum()) / max(1.0, tot_bytes.sum()) / ln2)
                swi_util = comb_gain - 2.5e-6 * 18.0
                info[f"swiglu_tta_{lr_cand:.1e}"] = (round(cal_gain, 6), round(val_gain, 6))
                if cal_gain >= 0.00022 and val_gain >= 0.00018 and swi_util > best_swi_util:
                    cfg_try = dict(chosen_cfg, swiglu_tta_lr=float(lr_cand), swiglu_tta_chunk=swi_chunk)
                    cau_err = _verify_causality(model, ctok, device, seq_len, cfg_try, hf_dev, pointer=pointer)
                    info["swiglu_tta_causal_err"] = round(cau_err, 8)
                    if math.isfinite(cau_err) and cau_err <= 1e-4:
                        best_swi_lr = float(lr_cand)
                        best_swi_util = swi_util
                        info["swiglu_tta_cal_gain_bpb"] = round(cal_gain, 6)
                        info["swiglu_tta_gain_bpb"] = round(val_gain, 6)

        if rank == 0 and best_swi_lr > 0.0:
            chosen_cfg["swiglu_tta_lr"] = best_swi_lr
            chosen_cfg["swiglu_tta_chunk"] = swi_chunk
        if use_ddp:
            pkg = [chosen_cfg, info]
            dist.broadcast_object_list(pkg, src=0)
            chosen_cfg, info = pkg[0], pkg[1]

    del cached_wins

    if rank == 0:
        info["cal_s"] = round(time.perf_counter() - t0, 2)
        print("[calibrate]", info, flush=True)
    return chosen_cfg, info
