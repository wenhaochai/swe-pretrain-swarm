"""3-Level Out-of-Sample Stacked Inference Calibration (`sr-25/exp02`).

Grounded in Wolpert (1992) Stacked Generalization, Krause et al. (2019), Sun et al. (2024),
and Lakshminarayanan et al. (2017):
  - Level 1a (`calibrate_member_tta`): Per-backbone selection over Static vs 3TS Spherical Head
    vs Joint Analytic Last-SwiGLU + 3TS Spherical Head (`swiglu_ttt.py`) using a SINGLE attention
    forward pass (`hidden_pre_last_mlp`) per holdout window.
  - Level 1b (`calibrate_ensemble_tta`): Exact probability-space mixture weight `alpha` optimization
    (`log(alpha * P_A + (1 - alpha) * P_B)`) on unseen-repo holdout `fit` + `val` splits.
  - Level 3 (`calibrate_rendercopy_bonus`): Exact 9-parameter `RenderCopy Bonus` log-partition
    calibration strictly on top of Level-1 (`Ensemble + TTA`) + Level-2 (`Dual-Backbone SessionPointer`).
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import rendercopy as R
import swiglu_ttt
from pointer import call_positions
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def _build_tta_candidates(seq_len: int, smoke_mode: bool):
    if smoke_mode:
        chk = max(64, min(128, max(64, seq_len // 3)))
        return [
            {"name": "static", "enabled": False, "lr_head": 0.0, "eta_mlp": 0.0},
            {
                "name": "3ts_smoke",
                "enabled": True,
                "head_mode": "sph_multits",
                "chunk": chk,
                "eta_mlp": 0.0,
                "eta_ultra": 0.12,
                "eta_fast": 0.20,
                "eta_slow": 0.07,
                "dec_ultra": 0.42,
                "dec_fast": 0.12,
                "dec_slow": 0.010,
                "gamma_conj": 0.12,
                "gamma_neg": 0.92,
                "r0_pow": 0.90,
                "w_think_ident": 0.12,
            },
            {
                "name": "swiglu_3ts_smoke",
                "enabled": True,
                "head_mode": "sph_multits",
                "chunk": chk,
                "eta_mlp": 0.020,
                "decay_mlp": 0.02,
                "clip_rms": 2.0,
                "eta_ultra": 0.12,
                "eta_fast": 0.20,
                "eta_slow": 0.07,
                "dec_ultra": 0.42,
                "dec_fast": 0.12,
                "dec_slow": 0.010,
                "gamma_conj": 0.12,
                "gamma_neg": 0.92,
                "r0_pow": 0.90,
                "w_think_ident": 0.12,
            },
        ]
    return [
        {"name": "static", "enabled": False, "lr_head": 0.0, "eta_mlp": 0.0},
        {
            "name": "swiglu_3ts_512_xlow",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.008,
            "decay_mlp": 0.015,
            "clip_rms": 2.0,
            "eta_ultra": 0.030,
            "eta_fast": 0.080,
            "eta_slow": 0.028,
            "dec_ultra": 0.28,
            "dec_fast": 0.070,
            "dec_slow": 0.006,
            "gamma_conj": 0.08,
            "gamma_neg": 0.95,
            "r0_pow": 0.92,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_2ts_512_low",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.012,
            "decay_mlp": 0.018,
            "clip_rms": 2.0,
            "eta_ultra": 0.0,
            "eta_fast": 0.095,
            "eta_slow": 0.036,
            "dec_ultra": 0.28,
            "dec_fast": 0.075,
            "dec_slow": 0.007,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "3ts_512_mild",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.0,
            "eta_ultra": 0.045,
            "eta_fast": 0.110,
            "eta_slow": 0.038,
            "dec_ultra": 0.30,
            "dec_fast": 0.075,
            "dec_slow": 0.006,
            "gamma_conj": 0.12,
            "gamma_neg": 0.93,
            "r0_pow": 0.91,
            "w_think_ident": 0.12,
        },
        {
            "name": "3ts_256_mid",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.0,
            "eta_ultra": 0.140,
            "eta_fast": 0.220,
            "eta_slow": 0.085,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.12,
            "gamma_neg": 0.92,
            "r0_pow": 0.90,
            "w_think_ident": 0.12,
        },
        {
            "name": "3ts_256_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.0,
            "eta_ultra": 0.240,
            "eta_fast": 0.360,
            "eta_slow": 0.140,
            "dec_ultra": 0.42,
            "dec_fast": 0.120,
            "dec_slow": 0.010,
            "gamma_conj": 0.12,
            "gamma_neg": 0.92,
            "r0_pow": 0.90,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_only_256",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.025,
            "decay_mlp": 0.020,
            "clip_rms": 2.0,
            "eta_ultra": 0.0,
            "eta_fast": 0.0,
            "eta_slow": 0.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_mild",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.014,
            "decay_mlp": 0.020,
            "clip_rms": 2.0,
            "eta_ultra": 0.140,
            "eta_fast": 0.220,
            "eta_slow": 0.085,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.12,
            "gamma_neg": 0.92,
            "r0_pow": 0.90,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.024,
            "decay_mlp": 0.020,
            "clip_rms": 2.0,
            "eta_ultra": 0.220,
            "eta_fast": 0.340,
            "eta_slow": 0.130,
            "dec_ultra": 0.42,
            "dec_fast": 0.120,
            "dec_slow": 0.010,
            "gamma_conj": 0.12,
            "gamma_neg": 0.92,
            "r0_pow": 0.90,
            "w_think_ident": 0.12,
        },
        {
            "name": "2ts_512_clean",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.0,
            "eta_ultra": 0.0,
            "eta_fast": 0.120,
            "eta_slow": 0.045,
            "dec_ultra": 0.30,
            "dec_fast": 0.080,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "3ts_256_clean",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.0,
            "eta_ultra": 0.140,
            "eta_fast": 0.240,
            "eta_slow": 0.090,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.08,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_clean",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.022,
            "decay_mlp": 0.020,
            "clip_rms": 2.0,
            "eta_ultra": 0.140,
            "eta_fast": 0.240,
            "eta_slow": 0.090,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.08,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_strong",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.042,
            "decay_mlp": 0.030,
            "clip_rms": 2.0,
            "eta_ultra": 0.240,
            "eta_fast": 0.360,
            "eta_slow": 0.140,
            "dec_ultra": 0.42,
            "dec_fast": 0.120,
            "dec_slow": 0.010,
            "gamma_conj": 0.12,
            "gamma_neg": 0.92,
            "r0_pow": 0.90,
            "w_think_ident": 0.12,
        },
    ]


def _prepare_holdout_windows(ctok, holdout_texts, seq_len: int, rank: int, world: int):
    """Pre-tokenize local rank's LPT-balanced holdout windows and exact tool_args scoring indices once."""
    stride = max(1, seq_len // 2)
    byte_vec = np.zeros(2, dtype=np.float64)
    windows = []
    eff_world = max(1, int(world))
    loads = [0] * eff_world
    my_docs = []
    for d in sorted(range(len(holdout_texts)), key=lambda i: (-len(holdout_texts[i]), i)):
        r_min = min(range(eff_world), key=lambda r: (loads[r], r))
        loads[r_min] += max(1, len(holdout_texts[d]))
        if r_min == rank:
            my_docs.append(d)

    for d in my_docs:
        txt = holdout_texts[d]
        ids = ctok.encode(txt)
        if len(ids) < 2:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
        part = int(d % 5 == 0)  # 0 = fit (80%), 1 = val (20%)
        byte_vec[part] += span_bytes(txt, spans)
        prev = 0
        for lo in range(0, len(ids), stride):
            hi = min(lo + seq_len, len(ids))
            y = ids[lo:hi]
            idx = np.nonzero(mask[lo + 1 : hi])[0]
            idx = idx[idx + lo + 1 >= prev]
            prev = hi
            if len(idx) > 0:
                windows.append((part, y, idx))
            if hi == len(ids):
                break
    return windows, byte_vec


@torch.no_grad()
def calibrate_member_tta(
    name: str,
    model,
    ctok,
    head_fisher,
    swiglu_grms,
    windows,
    byte_vec_local: np.ndarray,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Calibrate Level-1 Analytic Last-SwiGLU + 3TS Spherical TTA for one backbone member,
    returning `(win_cfg, member_info, local_win_target_logprobs, local_token_parts)`.
    """
    t0 = time.perf_counter()
    wrap = M._M(model, ctok, device, seq_len, head_fisher=head_fisher, swiglu_grms=swiglu_grms)
    Wh0 = model.lm_head.weight.detach().float()
    fsh = wrap.head_fisher
    bij_lut = wrap._bij_lut
    eot_id = wrap.eot_id

    cands = _build_tta_candidates(seq_len, smoke_mode)
    n_cands = len(cands)
    nll_mat = np.zeros((n_cands, 2), dtype=np.float64)
    cand_lp_rows = [[] for _ in range(n_cands)]
    tok_parts = []

    for part, y, idx in windows:
        y_t = torch.as_tensor(y, dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(y_t[None], eos_id=wrap.eos_id)
        cos_r = wrap._rope[0].index_select(0, pos_r)
        sin_r = wrap._rope[1].index_select(0, pos_r)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (y_t == eot_id) if eot_id >= 0 else (~dk_r)

        xm, hm = model.hidden_pre_last_mlp(
            y_t, cos_r, sin_r, dk_r, cu_r, max(1, len(y)), log_pos=lp_r, sink_local=sl_r
        )
        h_st = swiglu_ttt.finish_static_last_swiglu(model, xm, hm)
        w_np, rst_np = M.compute_causal_role_and_reset(y, wrap._role_tbl, w_think_ident=0.12)
        w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

        idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
        tgt_t = y_t[idx_t + 1]
        tok_parts.append(np.full(len(idx), part, dtype=np.int8))

        for k_idx, c_cfg in enumerate(cands):
            en = bool(c_cfg.get("enabled", False))
            eta_mlp = float(c_cfg.get("eta_mlp", 0.0))
            if not en:
                lg = M._ieee_fp32_linear_chunked(h_st, Wh0, chunk=4096)
            elif eta_mlp > 0.0 and getattr(model.layers[-1], "mlp_dim", 0) > 0:
                lg = swiglu_ttt.dyn_swiglu_and_3ts_logits(
                    model, xm, hm, y_t, w_t, w_np, rst_np,
                    fsh, swiglu_grms, c_cfg,
                    M._precompute_chunk_sched, M.dyn_logits_from_h_static,
                    bij_lut=bij_lut, return_hidden=False, h_static_precomputed=h_st,
                )
            else:
                lg = M.dyn_logits_from_h_static(
                    Wh0, h_st, y_t, w_t, w_np, rst_np, fsh, c_cfg, bij_lut=bij_lut
                )

            lp_vec = np.empty(len(idx), dtype=np.float64)
            nll_sum = 0.0
            for a in range(0, len(idx), 256):
                b = min(len(idx), a + 256)
                z = idx_t[a:b]
                tg = tgt_t[a:b]
                sub = lg.index_select(0, z)
                log_p_sub = F.log_softmax(sub, dim=-1)
                tgt_lp = log_p_sub.gather(1, tg[:, None]).squeeze(1)
                lp_vec[a:b] = tgt_lp.double().cpu().numpy()
                nll_sum -= float(tgt_lp.double().sum().item())
            nll_mat[k_idx, part] += nll_sum
            cand_lp_rows[k_idx].append(lp_vec)
            del lg

        del xm, hm, h_st

    if use_ddp and dist.is_initialized() and world > 1:
        sync_buf = torch.zeros((n_cands * 2 + 2,), dtype=torch.float64, device=device)
        sync_buf[: n_cands * 2] = torch.from_numpy(nll_mat.reshape(-1)).to(device)
        sync_buf[n_cands * 2 :] = torch.from_numpy(byte_vec_local).to(device)
        dist.all_reduce(sync_buf)
        sync_np = sync_buf.cpu().numpy()
        nll_tot = sync_np[: n_cands * 2].reshape(n_cands, 2)
        bytes_tot = sync_np[n_cands * 2 :]
    else:
        nll_tot = nll_mat
        bytes_tot = byte_vec_local

    fit_denom = max(1.0, bytes_tot[0]) * math.log(2.0)
    val_denom = max(1.0, bytes_tot[1]) * math.log(2.0)
    fit_bpb = nll_tot[:, 0] / fit_denom
    val_bpb = nll_tot[:, 1] / val_denom

    win_k = 0
    if n_cands > 1 and bytes_tot[0] > 0:
        best_k = 1 + int(np.argmin(fit_bpb[1:]))
        fit_gain = float(fit_bpb[0] - fit_bpb[best_k])
        val_gain = float(val_bpb[0] - val_bpb[best_k]) if bytes_tot[1] > 0 else fit_gain
        min_req = 0.0 if smoke_mode else 0.00012
        if fit_gain >= min_req and val_gain > 0.0:
            win_k = best_k

    win_cfg = dict(cands[win_k])
    win_name = win_cfg.pop("name", "static")
    dt_s = round(time.perf_counter() - t0, 2)
    cand_report = {
        cands[k]["name"]: (round(float(fit_bpb[k]), 5), round(float(val_bpb[k]), 5))
        for k in range(n_cands)
    }
    if rank == 0:
        print(
            f"[tta:{name}] selected={win_name} fit_bpb={fit_bpb[win_k]:.5f} "
            f"(vs static {fit_bpb[0]:.5f}, delta={fit_bpb[win_k] - fit_bpb[0]:+.5f}) "
            f"val_bpb={val_bpb[win_k]:.5f} (vs static {val_bpb[0]:.5f}, delta={val_bpb[win_k] - val_bpb[0]:+.5f}) "
            f"in {dt_s:.1f}s grid={cand_report}",
            flush=True,
        )

    win_lp = np.concatenate(cand_lp_rows[win_k], axis=0) if cand_lp_rows[win_k] else np.zeros(0, dtype=np.float64)
    part_vec = np.concatenate(tok_parts, axis=0) if tok_parts else np.zeros(0, dtype=np.int8)
    info = {
        "member": name,
        "selected": win_name,
        "static_fit_bpb": round(float(fit_bpb[0]), 6),
        "static_val_bpb": round(float(val_bpb[0]), 6),
        "win_fit_bpb": round(float(fit_bpb[win_k]), 6),
        "win_val_bpb": round(float(val_bpb[win_k]), 6),
        "wall_s": dt_s,
    }
    return win_cfg, info, win_lp, part_vec, bytes_tot


def calibrate_ensemble_tta(
    member_specs: list,
    ctok,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Calibrate per-member Level-1 TTA + probability-space mixture weights `ens_weights`."""
    windows, byte_vec_local = _prepare_holdout_windows(ctok, holdout_texts, seq_len, rank, world)
    win_cfgs = []
    member_infos = []
    local_lps = []
    part_vec_ref = None
    bytes_tot = byte_vec_local

    for mspec in member_specs:
        wcfg, minfo, lp_m, pvec, btot = calibrate_member_tta(
            name=mspec["name"],
            model=mspec["model"],
            ctok=ctok,
            head_fisher=mspec.get("head_fisher"),
            swiglu_grms=mspec.get("swiglu_grms"),
            windows=windows,
            byte_vec_local=byte_vec_local,
            seq_len=seq_len,
            device=device,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            smoke_mode=smoke_mode,
        )
        win_cfgs.append(wcfg)
        member_infos.append(minfo)
        local_lps.append(lp_m)
        part_vec_ref = pvec
        bytes_tot = btot

    n_mem = len(member_specs)
    if n_mem == 1:
        ens_info = {
            "members": member_infos,
            "ens_weights": [1.0],
            "ens_fit_bpb": member_infos[0]["win_fit_bpb"],
            "ens_val_bpb": member_infos[0]["win_val_bpb"],
        }
        return win_cfgs, [1.0], ens_info

    local_pack = (local_lps[0], local_lps[1], part_vec_ref)
    if use_ddp and dist.is_initialized() and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_pack)
    else:
        gathered = [local_pack]

    ens_weights = [0.5, 0.5]
    ens_info = {"members": member_infos}
    if rank == 0:
        lp0_all = np.concatenate([g[0] for g in gathered if len(g[0]) > 0], axis=0) if any(len(g[0]) > 0 for g in gathered) else np.zeros(0, dtype=np.float64)
        lp1_all = np.concatenate([g[1] for g in gathered if len(g[1]) > 0], axis=0) if any(len(g[1]) > 0 for g in gathered) else np.zeros(0, dtype=np.float64)
        prt_all = np.concatenate([g[2] for g in gathered if len(g[2]) > 0], axis=0) if any(len(g[2]) > 0 for g in gathered) else np.zeros(0, dtype=np.int8)

        if len(lp0_all) > 0 and len(lp0_all) == len(lp1_all):
            fit_m = prt_all == 0
            val_m = prt_all == 1
            fit_den = max(1.0, float(bytes_tot[0])) * math.log(2.0)
            val_den = max(1.0, float(bytes_tot[1])) * math.log(2.0)

            def _bpb_at_alpha(alpha: float):
                if alpha >= 1.0 - 1e-9:
                    lp = lp0_all
                elif alpha <= 1e-9:
                    lp = lp1_all
                else:
                    lp = np.logaddexp(lp0_all + math.log(alpha), lp1_all + math.log(1.0 - alpha))
                fb = float(-lp[fit_m].sum() / fit_den) if fit_m.any() else 0.0
                vb = float(-lp[val_m].sum() / val_den) if val_m.any() else fb
                return fb, vb

            bpb_a_fit, bpb_a_val = _bpb_at_alpha(1.0)
            bpb_b_fit, bpb_b_val = _bpb_at_alpha(0.0)
            bpb_half_fit, bpb_half_val = _bpb_at_alpha(0.5)

            grid_alphas = [round(0.15 + 0.025 * k, 4) for k in range(29)]
            best_a = 0.50
            best_fit = bpb_half_fit
            for a in grid_alphas:
                fb, _ = _bpb_at_alpha(a)
                if fb < best_fit:
                    best_fit = fb
                    best_a = a
            _, best_val = _bpb_at_alpha(best_a)
            if val_m.any() and best_val > bpb_half_val:
                # Shrink halfway toward uniform 0.50 if val slightly prefers uniform
                shrunk_a = round(0.5 * best_a + 0.25, 4)
                s_fit, s_val = _bpb_at_alpha(shrunk_a)
                if s_val <= bpb_half_val:
                    best_a, best_fit, best_val = shrunk_a, s_fit, s_val
                else:
                    best_a, best_fit, best_val = 0.50, bpb_half_fit, bpb_half_val

            ens_weights = [round(float(best_a), 4), round(float(1.0 - best_a), 4)]
            best_single_val = min(bpb_a_val, bpb_b_val)
            ens_info.update({
                "ens_weights": ens_weights,
                "member_a_fit_bpb": round(bpb_a_fit, 6),
                "member_a_val_bpb": round(bpb_a_val, 6),
                "member_b_fit_bpb": round(bpb_b_fit, 6),
                "member_b_val_bpb": round(bpb_b_val, 6),
                "ens_50_50_val_bpb": round(bpb_half_val, 6),
                "ens_fit_bpb": round(best_fit, 6),
                "ens_val_bpb": round(best_val, 6),
                "ens_val_gain_vs_best_single": round(best_single_val - best_val, 6),
            })
            print(
                f"[ensemble-l1] weights={ens_weights} "
                f"A_val={bpb_a_val:.5f} B_val={bpb_b_val:.5f} "
                f"ens_50_50_val={bpb_half_val:.5f} ens_opt_val={best_val:.5f} "
                f"(gain vs best single: {best_single_val - best_val:+.5f} BPB)",
                flush=True,
            )

    if use_ddp and dist.is_initialized() and world > 1:
        bcast = [ens_weights, ens_info]
        dist.broadcast_object_list(bcast, src=0)
        ens_weights, ens_info = bcast[0], bcast[1]
    return win_cfgs, ens_weights, ens_info


@torch.no_grad()
def calibrate_rendercopy_bonus(
    ens_wrap: M._EnsembleM,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Calibrate Level-3 `RenderCopy Bonus` strictly on top of Level-1 (`Ensemble + TTA`)
    + Level-2 (`SessionPointer`) log-probabilities.
    """
    t0 = time.perf_counter()
    ctok = ens_wrap.tok
    prev_bonus = ens_wrap.bonus
    ens_wrap.bonus = None

    windows, byte_vec_local = _prepare_holdout_windows(ctok, holdout_texts, seq_len, rank, world)
    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    totals[0, 1] = byte_vec_local[0]
    totals[1, 1] = byte_vec_local[1]

    for part, y, idx in windows:
        y_t = torch.as_tensor(y, dtype=torch.long, device=device)
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
        logits = ens_wrap.logits(y_t[None])[0]

        for i in range(0, len(idx), 256):
            z = idx_t[i : i + 256]
            lg = logits.index_select(0, z)
            totals[part, 0] += F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()

        p, c, f = R.candidates(y, ctok)
        sel = np.isin(p, idx)
        p, c, f = p[sel], c[sel], f[sel]
        for i in range(0, len(p), 512):
            z = torch.as_tensor(p[i : i + 512], dtype=torch.long, device=device)
            ck = torch.as_tensor(c[i : i + 512], dtype=torch.long, device=device)
            fk = torch.as_tensor(f[i : i + 512], dtype=torch.float32, device=device)
            lg = logits.index_select(0, z)
            g, lse, _ = R.enrich(lg, ck, fk)
            tgt = y_t[z + 1, None]
            ll = lg.gather(1, tgt) - lse
            hit = (ck == tgt) & (fk[:, :, 0] != 0)
            samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
        del logits

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]), totals)
    if use_ddp and dist.is_initialized() and world > 1:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_sd = None
    rc_info = {}
    if rank == 0:
        train = _flatten([s[0] for s in allparts if s[0] is not None])
        val = _flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        fit_base_bpb = float(raw[0, 0] / max(1.0, raw[0, 1]) / math.log(2.0))
        val_base_bpb = float(raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0))
        rc_info = {
            "fit_l1_l2_bpb": round(fit_base_bpb, 6),
            "val_l1_l2_bpb": round(val_base_bpb, 6),
            "val_gain_bpb": 0.0,
            "activated": False,
        }
        if train is not None and val is not None and len(train[0]) > 0 and len(val[0]) > 0:
            data = tuple(v.to(device) for v in train)
            valid = tuple(v.to(device) for v in val)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50)) * hit).sum(1)
                )

            n_bonus_it = 40 if smoke_mode else 450
            bsz = min(512, max(16, len(data[0])))
            with torch.enable_grad():
                for _ in range(n_bonus_it):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = _cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            fit_gain = -sum(
                _cost(*(v[i : i + 1024] for v in data)).sum().item()
                for i in range(0, len(data[0]), 1024)
            )
            val_gain = -sum(
                _cost(*(v[i : i + 1024] for v in valid)).sum().item()
                for i in range(0, len(valid[0]), 1024)
            )
            fit_gain_bpb = float(fit_gain / max(1.0, raw[0, 1]) / math.log(2.0))
            val_gain_bpb = float(val_gain / max(1.0, raw[1, 1]) / math.log(2.0))
            min_gain = -1.0 if smoke_mode else 0.00003
            if fit_gain_bpb > 0.0 and val_gain_bpb >= min_gain:
                bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
                rc_info["activated"] = True
            rc_info.update({
                "fit_gain_bpb": round(fit_gain_bpb, 6),
                "val_gain_bpb": round(val_gain_bpb, 6),
                "final_val_bpb": round(val_base_bpb - (val_gain_bpb if rc_info["activated"] else 0.0), 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "wall_s": round(time.perf_counter() - t0, 2),
            })
        print(f"[rendercopy-l3] {rc_info}", flush=True)

    if use_ddp and dist.is_initialized() and world > 1:
        bcast = [bonus_sd, rc_info]
        dist.broadcast_object_list(bcast, src=0)
        bonus_sd, rc_info = bcast[0], bcast[1]

    if bonus_sd:
        ens_wrap.bonus = R.Bonus().to(device).eval()
        ens_wrap.bonus.load_state_dict({k: torch.as_tensor(v, device=device) for k, v in bonus_sd.items()})
    else:
        ens_wrap.bonus = prev_bonus
    return bonus_sd, rc_info


def calibrate_dynamic_eval(
    model, ctok, head_fisher, holdout_texts, seq_len, dyn_chunk,
    device, rank, world, use_ddp, smoke_mode=False, pointer=None, swiglu_grms=None,
):
    """Single-model compatibility entry point."""
    win_cfgs, ens_weights, ens_info = calibrate_ensemble_tta(
        [{"name": "single", "model": model, "head_fisher": head_fisher, "swiglu_grms": swiglu_grms}],
        ctok, holdout_texts, seq_len, device, rank, world, use_ddp, smoke_mode=smoke_mode,
    )
    cfg = dict(win_cfgs[0])
    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=cfg, head_fisher=head_fisher, pointer=pointer, swiglu_grms=swiglu_grms)
    bonus_sd, rc_info = calibrate_rendercopy_bonus(
        wrap, holdout_texts, seq_len, device, rank, world, use_ddp, smoke_mode=smoke_mode
    )
    if bonus_sd:
        cfg["bonus"] = bonus_sd
    out_info = {"tta": ens_info, "rendercopy": rc_info}
    return cfg, out_info
