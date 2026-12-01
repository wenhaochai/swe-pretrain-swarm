"""4-Stage LPT-Balanced Byte-Weighted Out-of-Sample Stacked Inference Calibration (`sr-17/exp03`).

Grounded in Wolpert (1992) Stacked Generalization, Krause et al. (2019), Sun et al. (2024),
Lakshminarayanan et al. (2017), and Guo et al. (2017):
  - Level 1a (`calibrate_member_tta`): Per-backbone selection over Static vs 2TS/3TS Spherical Head
    vs Joint Pure-FP32 Analytic Last-SwiGLU + 2TS/3TS Spherical Head (`swiglu_ttt.py`) using a SINGLE
    attention forward pass (`hidden_pre_last_mlp`) per holdout window, gated by pooled byte-weighted BPB.
  - Level 1b (`calibrate_ensemble_tta`): Exact K-member probability-space mixture weight `w_k` + per-member
    inverse-temperature `inv_T_k` calibration (`log sum_k w_k P_k(y; inv_T_k)`) with L2 prior and strict
    validation gating + shrinkage on unseen-repo holdout `fit` + `val` splits.
  - Level 3 (`calibrate_rendercopy_bonus`): Cosine-annealed `RenderCopy-V3 Bonus` (with rival-margin)
    log-partition calibration strictly on top of Level-1 (`Ensemble + TTA + Temp`) + Level-2 (`SessionPointer`).
"""
import copy
import itertools
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import rendercopy as R
import swiglu_ttt
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

_INV_T_GRID_FULL = (0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.09, 1.12, 1.16)
_INV_T_GRID_SMOKE = (0.96, 1.00, 1.04)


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
                "dec_ultra": 0.38,
                "dec_fast": 0.105,
                "dec_slow": 0.008,
                "gamma_conj": 0.0,
                "gamma_neg": 1.0,
                "r0_pow": 1.0,
                "w_think_ident": 0.12,
            },
            {
                "name": "swiglu_3ts_smoke",
                "enabled": True,
                "head_mode": "sph_multits",
                "chunk": chk,
                "eta_mlp": 0.012,
                "decay_mlp": 0.02,
                "clip_rms": 2.0,
                "eta_ultra": 0.12,
                "eta_fast": 0.20,
                "eta_slow": 0.07,
                "dec_ultra": 0.38,
                "dec_fast": 0.105,
                "dec_slow": 0.008,
                "gamma_conj": 0.0,
                "gamma_neg": 1.0,
                "r0_pow": 1.0,
                "w_think_ident": 0.12,
            },
        ]
    return [
        {"name": "static", "enabled": False, "lr_head": 0.0, "eta_mlp": 0.0},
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
            "name": "3ts_256_clean_mild",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.0,
            "eta_ultra": 0.100,
            "eta_fast": 0.180,
            "eta_slow": 0.068,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "3ts_256_clean_mid",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.0,
            "eta_ultra": 0.150,
            "eta_fast": 0.250,
            "eta_slow": 0.095,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "3ts_256_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.0,
            "eta_ultra": 0.160,
            "eta_fast": 0.260,
            "eta_slow": 0.100,
            "dec_ultra": 0.40,
            "dec_fast": 0.110,
            "dec_slow": 0.009,
            "gamma_conj": 0.08,
            "gamma_neg": 0.95,
            "r0_pow": 0.92,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_2ts_512_fine",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.005,
            "decay_mlp": 0.016,
            "clip_rms": 2.0,
            "eta_ultra": 0.0,
            "eta_fast": 0.105,
            "eta_slow": 0.040,
            "dec_ultra": 0.28,
            "dec_fast": 0.075,
            "dec_slow": 0.007,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_384_clean",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 384,
            "eta_mlp": 0.006,
            "decay_mlp": 0.018,
            "clip_rms": 2.0,
            "eta_ultra": 0.090,
            "eta_fast": 0.175,
            "eta_slow": 0.065,
            "dec_ultra": 0.34,
            "dec_fast": 0.095,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_xfine",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.004,
            "decay_mlp": 0.018,
            "clip_rms": 2.0,
            "eta_ultra": 0.120,
            "eta_fast": 0.210,
            "eta_slow": 0.080,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_fine",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.009,
            "decay_mlp": 0.020,
            "clip_rms": 2.0,
            "eta_ultra": 0.140,
            "eta_fast": 0.230,
            "eta_slow": 0.088,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_mid",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.016,
            "decay_mlp": 0.020,
            "clip_rms": 2.0,
            "eta_ultra": 0.150,
            "eta_fast": 0.250,
            "eta_slow": 0.095,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.012,
            "decay_mlp": 0.020,
            "clip_rms": 2.0,
            "eta_ultra": 0.150,
            "eta_fast": 0.240,
            "eta_slow": 0.090,
            "dec_ultra": 0.38,
            "dec_fast": 0.105,
            "dec_slow": 0.008,
            "gamma_conj": 0.08,
            "gamma_neg": 0.95,
            "r0_pow": 0.92,
            "w_think_ident": 0.12,
        },
        {
            "name": "swiglu_3ts_256_strong",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.026,
            "decay_mlp": 0.024,
            "clip_rms": 2.0,
            "eta_ultra": 0.200,
            "eta_fast": 0.320,
            "eta_slow": 0.120,
            "dec_ultra": 0.42,
            "dec_fast": 0.120,
            "dec_slow": 0.010,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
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
    inv_t_grid: tuple = _INV_T_GRID_FULL,
):
    """Calibrate Level-1 Analytic Last-SwiGLU + 2TS/3TS Spherical TTA for one backbone member,
    returning `(win_cfg, member_info, win_lp_tgrid [N_local, G_T], part_vec, bytes_tot)`.
    """
    t0 = time.perf_counter()
    wrap = M._M(model, ctok, device, seq_len, head_fisher=head_fisher, swiglu_grms=swiglu_grms)
    Wh0 = model.lm_head.weight.detach().float()
    fsh = wrap.head_fisher
    bij_lut = wrap._bij_lut
    eot_id = wrap.eot_id

    cands = _build_tta_candidates(seq_len, smoke_mode)
    n_cands = len(cands)
    n_temps = len(inv_t_grid)
    idx_t_one = inv_t_grid.index(1.0)
    inv_t_tensor = torch.tensor(inv_t_grid, dtype=torch.float32, device=device)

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

            lp_grid_win = np.empty((len(idx), n_temps), dtype=np.float32)
            nll_sum = 0.0
            for a in range(0, len(idx), 256):
                b = min(len(idx), a + 256)
                z = idx_t[a:b]
                tg = tgt_t[a:b]
                sub = lg.index_select(0, z).float()
                raw_tgt = sub.gather(1, tg[:, None])  # [m, 1]
                # Exact log_softmax(sub * inv_t) at all `n_temps` inverse temperatures
                lse_grid = torch.stack([torch.logsumexp(sub * inv_t, dim=-1) for inv_t in inv_t_grid], dim=1)
                lp_g = raw_tgt * inv_t_tensor[None, :] - lse_grid
                nll_sum -= float(lp_g[:, idx_t_one].double().sum().item())
                lp_grid_win[a:b] = lp_g.cpu().numpy()
            nll_mat[k_idx, part] += nll_sum
            cand_lp_rows[k_idx].append(lp_grid_win)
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
        min_req = 0.0 if smoke_mode else 0.00010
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

    win_lp_grid = (
        np.concatenate(cand_lp_rows[win_k], axis=0)
        if cand_lp_rows[win_k]
        else np.zeros((0, n_temps), dtype=np.float32)
    )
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
    return win_cfg, info, win_lp_grid, part_vec, bytes_tot


def _optimize_simplex_weights(lp_fit_mk: torch.Tensor, fit_den: float, n_steps: int = 160, l2_reg: float = 2e-4):
    """Optimize `w = softmax(alpha)` over `[N_fit, K]` log-probs with mild L2 shrinkage toward uniform."""
    K = int(lp_fit_mk.shape[1])
    if lp_fit_mk.shape[0] == 0 or K <= 1:
        return [1.0 / max(1, K)] * max(1, K)
    alpha = torch.zeros(K, dtype=torch.float64, device=lp_fit_mk.device, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=0.05)
    lp_d = lp_fit_mk.double()
    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad()
            a_centered = alpha - alpha.mean()
            lw = F.log_softmax(a_centered, dim=0)
            mix_lp = torch.logsumexp(lp_d + lw[None, :], dim=1)
            nll_bpb = -mix_lp.sum() / fit_den
            loss = nll_bpb + l2_reg * a_centered.square().sum()
            loss.backward()
            opt.step()
    with torch.no_grad():
        w = torch.softmax(alpha - alpha.mean(), dim=0).clamp(min=0.05)
        w = (w / w.sum()).cpu().tolist()
    return [float(x) for x in w]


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
    """Calibrate per-member Level-1 TTA + K-member probability-space `(ens_weights, ens_inv_temps)`."""
    inv_t_grid = _INV_T_GRID_SMOKE if smoke_mode else _INV_T_GRID_FULL
    idx_t_one = inv_t_grid.index(1.0)
    windows, byte_vec_local = _prepare_holdout_windows(ctok, holdout_texts, seq_len, rank, world)
    win_cfgs = []
    member_infos = []
    local_lp_grids = []
    part_vec_ref = None
    bytes_tot = byte_vec_local

    for mspec in member_specs:
        wcfg, minfo, lp_grid_m, pvec, btot = calibrate_member_tta(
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
            inv_t_grid=inv_t_grid,
        )
        win_cfgs.append(wcfg)
        member_infos.append(minfo)
        local_lp_grids.append(lp_grid_m)
        part_vec_ref = pvec
        bytes_tot = btot

    n_mem = len(member_specs)
    if n_mem == 1:
        ens_info = {
            "members": member_infos,
            "ens_weights": [1.0],
            "ens_inv_temps": [1.0],
            "ens_fit_bpb": member_infos[0]["win_fit_bpb"],
            "ens_val_bpb": member_infos[0]["win_val_bpb"],
        }
        return win_cfgs, [1.0], [1.0], ens_info

    # Stack local `[N_local, K, G_T]`
    if len(local_lp_grids[0]) > 0:
        local_stack = np.stack(local_lp_grids, axis=1)
    else:
        local_stack = np.zeros((0, n_mem, len(inv_t_grid)), dtype=np.float32)
    local_pack = (local_stack, part_vec_ref)

    if use_ddp and dist.is_initialized() and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_pack)
    else:
        gathered = [local_pack]

    unif_w = [round(1.0 / n_mem, 6)] * n_mem
    unif_w[-1] = round(1.0 - sum(unif_w[:-1]), 6)
    ens_weights = list(unif_w)
    ens_inv_temps = [1.0] * n_mem
    ens_info = {"members": member_infos}

    if rank == 0:
        non_empty = [g for g in gathered if len(g[0]) > 0]
        if non_empty:
            lp_all_np = np.concatenate([g[0] for g in non_empty], axis=0)  # [N, K, G_T]
            prt_all_np = np.concatenate([g[1] for g in non_empty], axis=0)  # [N]
        else:
            lp_all_np = np.zeros((0, n_mem, len(inv_t_grid)), dtype=np.float32)
            prt_all_np = np.zeros((0,), dtype=np.int8)

        if len(lp_all_np) > 0:
            lp_all = torch.from_numpy(lp_all_np).to(device=device, dtype=torch.float64)
            prt_t = torch.from_numpy(prt_all_np).to(device=device)
            fit_m = prt_t == 0
            val_m = prt_t == 1
            fit_den = max(1.0, float(bytes_tot[0])) * math.log(2.0)
            val_den = max(1.0, float(bytes_tot[1])) * math.log(2.0)

            def _eval_wt(weights_list, t_idx_tuple):
                lw = torch.tensor([math.log(max(1e-8, w)) for w in weights_list], dtype=torch.float64, device=device)
                cols = [lp_all[:, m_i, t_idx_tuple[m_i]] + lw[m_i] for m_i in range(n_mem)]
                mix = torch.logsumexp(torch.stack(cols, dim=1), dim=1)
                fb = float(-mix[fit_m].sum().item() / fit_den) if bool(fit_m.any()) else 0.0
                vb = float(-mix[val_m].sum().item() / val_den) if bool(val_m.any()) else fb
                return fb, vb

            t_one_tup = tuple([idx_t_one] * n_mem)
            unif_fit, unif_val = _eval_wt(unif_w, t_one_tup)

            single_vals = []
            for m_i in range(n_mem):
                w_one = [1.0 if j == m_i else 1e-12 for j in range(n_mem)]
                sf, sv = _eval_wt(w_one, t_one_tup)
                single_vals.append((sf, sv))

            # Step 1: Optimize `w` at `inv_T = 1.0`
            lp_fit_t1 = lp_all[fit_m, :, idx_t_one] if bool(fit_m.any()) else lp_all[:, :, idx_t_one]
            w_t1 = _optimize_simplex_weights(lp_fit_t1, fit_den, n_steps=(40 if smoke_mode else 160), l2_reg=2e-4)
            wt1_fit, wt1_val = _eval_wt(w_t1, t_one_tup)

            # Step 2: Exact search over `inv_T_grid^K` at `w_t1` on `fit_m` (729 combos for K=3 -> <15ms on GPU)
            best_t_tup = t_one_tup
            best_wt_w = list(w_t1)
            best_wt_fit, best_wt_val = wt1_fit, wt1_val
            if bool(fit_m.any()) and n_mem <= 4:
                lw_t1 = torch.tensor([math.log(max(1e-8, w)) for w in w_t1], dtype=torch.float64, device=device)
                lp_fit_sub = lp_all[fit_m]  # [N_fit, K, G_T]
                all_tups = list(itertools.product(range(len(inv_t_grid)), repeat=n_mem))
                tup_scores = []
                for b0 in range(0, len(all_tups), 128):
                    batch_tups = all_tups[b0 : b0 + 128]
                    idx_mat = torch.tensor(batch_tups, dtype=torch.long, device=device)  # [B_t, K]
                    # Gather `[N_fit, B_t, K]`
                    g_parts = [lp_fit_sub[:, m_i, idx_mat[:, m_i]] + lw_t1[m_i] for m_i in range(n_mem)]
                    mix_b = torch.logsumexp(torch.stack(g_parts, dim=-1), dim=-1)  # [N_fit, B_t]
                    # Mild quadratic penalty toward inv_T = 1.0 (`5e-5` BPB per step away)
                    dist_pen = 2e-5 * (idx_mat.double() - float(idx_t_one)).square().sum(dim=-1)
                    bpb_b = (-mix_b.sum(dim=0) / fit_den) + dist_pen
                    for off_i, sc in enumerate(bpb_b.cpu().tolist()):
                        tup_scores.append((sc, batch_tups[off_i]))
                tup_scores.sort(key=lambda x: x[0])
                for _, cand_tup in tup_scores[: (2 if smoke_mode else 4)]:
                    cols_f = torch.stack([lp_fit_sub[:, m_i, cand_tup[m_i]] for m_i in range(n_mem)], dim=1)
                    w_cand = _optimize_simplex_weights(cols_f, fit_den, n_steps=(30 if smoke_mode else 100), l2_reg=2e-4)
                    cf, cv = _eval_wt(w_cand, cand_tup)
                    if cf < best_wt_fit:
                        best_wt_fit, best_wt_val = cf, cv
                        best_t_tup = cand_tup
                        best_wt_w = w_cand

            # Step 3: Strict validation gate + shrinkage across `(best_wt_w, best_t_tup)`, `(w_t1, 1.0)`, `(shrunk, 1.0)`, `(unif, 1.0)`
            candidates_l1b = [
                ("unif_t1", unif_w, t_one_tup, unif_fit, unif_val),
                ("optw_t1", w_t1, t_one_tup, wt1_fit, wt1_val),
                (
                    "shrunkw_t1",
                    [0.5 * a + 0.5 * b for a, b in zip(w_t1, unif_w)],
                    t_one_tup,
                    *_eval_wt([0.5 * a + 0.5 * b for a, b in zip(w_t1, unif_w)], t_one_tup),
                ),
                ("optwt", best_wt_w, best_t_tup, best_wt_fit, best_wt_val),
            ]
            # Pick lowest validation BPB (breaking ties in favor of simpler model)
            picked_tag, picked_w, picked_t_tup, picked_fit, picked_val = min(
                candidates_l1b, key=lambda x: (round(x[4], 7), round(x[3], 7))
            )
            ens_weights = [round(float(w), 5) for w in picked_w]
            ens_weights[-1] = round(1.0 - sum(ens_weights[:-1]), 5)
            ens_inv_temps = [float(inv_t_grid[idx_i]) for idx_i in picked_t_tup]

            best_single_val = min(sv for _, sv in single_vals)
            ens_info.update({
                "picked_l1b": picked_tag,
                "ens_weights": ens_weights,
                "ens_inv_temps": ens_inv_temps,
                "single_val_bpbs": [round(sv, 6) for _, sv in single_vals],
                "ens_unif_fit_bpb": round(unif_fit, 6),
                "ens_unif_val_bpb": round(unif_val, 6),
                "ens_fit_bpb": round(picked_fit, 6),
                "ens_val_bpb": round(picked_val, 6),
                "ens_val_gain_vs_best_single": round(best_single_val - picked_val, 6),
            })
            print(
                f"[ensemble-l1] picked={picked_tag} weights={ens_weights} inv_temps={ens_inv_temps} "
                f"singles_val={[round(sv, 5) for _, sv in single_vals]} "
                f"unif_val={unif_val:.5f} opt_val={picked_val:.5f} "
                f"(gain vs best single: {best_single_val - picked_val:+.5f} BPB)",
                flush=True,
            )
            del lp_all

    if use_ddp and dist.is_initialized() and world > 1:
        bcast = [ens_weights, ens_inv_temps, ens_info]
        dist.broadcast_object_list(bcast, src=0)
        ens_weights, ens_inv_temps, ens_info = bcast[0], bcast[1], bcast[2]
    return win_cfgs, ens_weights, ens_inv_temps, ens_info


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
    """Calibrate Level-3 `RenderCopy-V3 Bonus` strictly on top of Level-1 (`Ensemble + TTA + Temp`)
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
            opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=1e-4)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50)) * hit).sum(1)
                )

            def _eval_gain_nats(tup):
                return -sum(
                    _cost(*(v[i : i + 1024] for v in tup)).sum().item()
                    for i in range(0, len(tup[0]), 1024)
                )

            n_bonus_it = 40 if smoke_mode else 500
            eval_pts = {n_bonus_it} if smoke_mode else {200, 350, 500}
            bsz = min(512, max(16, len(data[0])))
            best_fit_gain = -1e18
            best_net_sd = copy.deepcopy(net.state_dict())

            for it in range(1, n_bonus_it + 1):
                frac = (it - 1) / max(1, n_bonus_it - 1)
                lr_cur = 0.0005 + 0.5 * (0.008 - 0.0005) * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                with torch.enable_grad():
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = _cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if it in eval_pts:
                    fg = _eval_gain_nats(data)
                    if fg > best_fit_gain:
                        best_fit_gain = fg
                        best_net_sd = copy.deepcopy(net.state_dict())

            net.load_state_dict(best_net_sd)
            fit_gain = _eval_gain_nats(data)
            val_gain = _eval_gain_nats(valid)
            fit_gain_bpb = float(fit_gain / max(1.0, raw[0, 1]) / math.log(2.0))
            val_gain_bpb = float(val_gain / max(1.0, raw[1, 1]) / math.log(2.0))
            min_gain = -1.0 if smoke_mode else 0.00003
            if fit_gain_bpb > 0.0 and val_gain_bpb >= min_gain:
                bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
                rc_info["activated"] = True
            rc_info.update({
                "fit_gain_bpb": round(fit_gain_bpb, 6),
                "val_gain_bpb": round(val_gain_bpb, 6),
                "margin_weight": round(float(net.margin_weight.item()), 4),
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
    win_cfgs, ens_weights, ens_inv_temps, ens_info = calibrate_ensemble_tta(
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
