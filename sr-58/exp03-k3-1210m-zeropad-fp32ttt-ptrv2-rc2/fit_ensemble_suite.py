"""Distributed Post-Training Suite for 2-Architecture Shared-Tokenizer Ensemble (`exp03`).

Runs strictly on /data/train unseen-repo holdout trajectories (`ptr_fit_docs_np` for fitting PointerV1/V2
and strictly disjoint `holdout_docs_np` for SWA, Dual-TS Spherical-Tangent TurnCausalTTT, exact ensemble
mixture weight/temperature calibration, and PointerV1/V2 selection). Never touches /data/dev.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import fit_pointer_v2 as FP2
import model as M
import pointer_v2 as PV2
import turn_ttt as TT


def _member_forward_doc(
    model,
    rope,
    seq: torch.Tensor,
    eos_id: int,
    eot_id: int,
    role_tbl,
    delim_ids,
    ttt_cfg: dict,
    head_fisher,
    bij_lut,
):
    if bool(ttt_cfg.get("enabled", False)) and int(seq.numel()) > 1:
        logits, h = TT.run_turn_causal_ttt(
            model,
            seq,
            seq.cpu(),
            rope,
            eos_id,
            eot_id,
            role_tbl,
            delim_ids,
            ttt_cfg,
            head_fisher=head_fisher,
            bij_lut=bij_lut,
        )
        return h, logits
    return FP2._static_forward_doc(model, rope, seq, eos_id, eot_id)


def _calibrate_member_swa_and_ttt(
    m_name: str,
    model,
    swa_sd,
    rope,
    head_fisher,
    tok,
    holdout_docs_np,
    eos_id: int,
    eot_id: int,
    tc_open: int,
    tc_close: int,
    ptr_eot: int,
    tok_blen: torch.Tensor,
    role_tbl,
    delim_ids,
    bij_lut,
    device,
    max_len: int,
    skip_top4_ttt: bool,
):
    rank, world = FP2._dist_info()
    t0 = time.perf_counter()
    holdout_local = [
        np.asarray(a[:max_len], dtype=np.int64)
        for a in FP2._shard_balanced(holdout_docs_np, rank, world, max_len=max_len)
        if len(a) >= 64
    ]

    # Fold compile-away SurfaceEmbedding bit-exact into [V, D] BEFORE Hyperball SWA so Frobenius
    # re-projection acts on true effective embeddings (no dead surface columns) and SWA eval uses 1x F.embedding.
    rows_surf = getattr(model, "surface_rows", None)
    if rows_surf is not None:
        import lexical as LEX

        with torch.no_grad():
            ids_v = torch.arange(model.embed.weight.shape[0], device=device, dtype=torch.long)
            if swa_sd is not None and "embed.weight" in swa_sd:
                w_swa_e = swa_sd["embed.weight"].to(device)
                swa_sd = dict(swa_sd)
                swa_sd["embed.weight"] = LEX.embed(ids_v, w_swa_e, rows_surf).to(w_swa_e.dtype).cpu()
            model.fold_surface_rows()

    # 1. Raw vs Tail-SWA on unseen-repo holdout
    b_raw, a_raw, c_raw = FP2._eval_holdout_static(
        model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device
    )
    del c_raw
    use_swa = False
    swa_mode = "raw"
    b_swa = float("nan")
    b_hb = float("nan")
    b_hb50 = float("nan")
    best_base_bpb = b_raw
    if swa_sd is not None:
        raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(device) for k, v in swa_sd.items()})
        model._ws_dirty = True
        model.eval()
        b_swa, a_swa, c_swa = FP2._eval_holdout_static(
            model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device
        )
        del c_swa

        hb_sd = FP2._make_hyperball_swa_sd(swa_sd, raw_sd)
        model.load_state_dict({k: v.to(device) for k, v in hb_sd.items()})
        model._ws_dirty = True
        model.eval()
        b_hb, a_hb, c_hb = FP2._eval_holdout_static(
            model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device
        )
        del c_hb

        blend50_sd = {
            k: (0.5 * raw_sd[k].float() + 0.5 * swa_sd[k].float()).to(raw_sd[k].dtype)
            if raw_sd[k].is_floating_point()
            else raw_sd[k]
            for k in raw_sd
        }
        hb50_sd = FP2._make_hyperball_swa_sd(blend50_sd, raw_sd)
        del blend50_sd
        model.load_state_dict({k: v.to(device) for k, v in hb50_sd.items()})
        model._ws_dirty = True
        model.eval()
        b_hb50, a_hb50, c_hb50 = FP2._eval_holdout_static(
            model, rope, holdout_local, eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, device
        )
        del c_hb50

        cands_swa = [(b_raw, "raw")]
        if math.isfinite(b_swa):
            cands_swa.append((b_swa, "swa_linear"))
        if math.isfinite(b_hb):
            cands_swa.append((b_hb, "swa_hyperball"))
        if math.isfinite(b_hb50):
            cands_swa.append((b_hb50, "swa_hb_50"))
        best_s_bpb, best_s_kind = min(cands_swa, key=lambda x: x[0])
        if best_s_kind == "swa_hb_50" and b_hb50 < b_raw - 5e-5:
            use_swa = True
            swa_mode = "swa_hb_50"
            best_base_bpb = b_hb50
        elif best_s_kind == "swa_hyperball" and b_hb < b_raw - 5e-5:
            use_swa = True
            swa_mode = "swa_hyperball"
            best_base_bpb = b_hb
            model.load_state_dict({k: v.to(device) for k, v in hb_sd.items()})
            model._ws_dirty = True
            model.eval()
        elif best_s_kind == "swa_linear" and b_swa < b_raw - 5e-5:
            use_swa = True
            swa_mode = "swa_linear"
            best_base_bpb = b_swa
            model.load_state_dict({k: v.to(device) for k, v in swa_sd.items()})
            model._ws_dirty = True
            model.eval()
        else:
            model.load_state_dict({k: v.to(device) for k, v in raw_sd.items()})
            model._ws_dirty = True
            model.eval()
        del raw_sd, hb_sd, hb50_sd

    if rank == 0:
        print(
            f"[ens:{m_name}] raw={b_raw:.5f} swa={b_swa:.5f} swa_hb={b_hb:.5f} swa_hb50={b_hb50:.5f} selected={swa_mode} (local_docs={len(holdout_local)})",
            flush=True,
        )

    # 2. Precompute frozen hidden states ONCE per holdout doc for fast head_only / last_mlp_head sweeps
    pre_last_mlp = []
    with torch.no_grad():
        for arr in holdout_local:
            seq = torch.from_numpy(arr).to(device)
            cu, mx_l, pos_ids, doc_keep = M.doc_boundaries_and_pos(seq.unsqueeze(0), eos_id=eos_id)
            cos = rope[0].index_select(0, pos_ids)
            sin = rope[1].index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (seq == eot_id) if eot_id >= 0 else (~doc_keep)
            x_mid_last = model.hidden_before_last_mlp(
                seq, cos, sin, doc_keep, cu, max(1, mx_l), log_pos=log_pos, sink_local=sink_local
            )
            h_static = model.hidden(
                seq, cos, sin, doc_keep, cu, max(1, mx_l), log_pos=log_pos, sink_local=sink_local
            )
            pre_last_mlp.append({"x_mid_last": x_mid_last.detach(), "h_static": h_static.detach()})

    # 2a. Per-Row Spherical Online Krause-RMS (clean 2TS & 3TS+conj across c256/c512, zero-sync) sweep
    fast_cands = [
        {"name": "ttt_head_2ts_c256",      "enabled": True, "scope": "head_only",     "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_head_ultra": 0.00, "eta_head_fast": 0.34, "lam_head_fast": 0.085, "eta_head_slow": 0.12, "lam_head_slow": 0.006, "max_row_step": 0.35, "max_rel_head": 0.28, "c_min": 128, "c_max": 256},
        {"name": "ttt_head_2ts_c512",      "enabled": True, "scope": "head_only",     "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_head_ultra": 0.00, "eta_head_fast": 0.38, "lam_head_fast": 0.110, "eta_head_slow": 0.15, "lam_head_slow": 0.010, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
        {"name": "ttt_head_2ts_c512_xlow", "enabled": True, "scope": "head_only",     "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_head_ultra": 0.00, "eta_head_fast": 0.18, "lam_head_fast": 0.095, "eta_head_slow": 0.07, "lam_head_slow": 0.008, "max_row_step": 0.25, "max_rel_head": 0.22, "c_min": 256, "c_max": 512},
        {"name": "ttt_head_3ts_c256_conj", "enabled": True, "scope": "head_only",     "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.14, "eta_head_ultra": 0.24, "lam_head_ultra": 0.40, "eta_head_fast": 0.34, "lam_head_fast": 0.110, "eta_head_slow": 0.14, "lam_head_slow": 0.008, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 128, "c_max": 256},
        {"name": "ttt_head_3ts_c512_conj", "enabled": True, "scope": "head_only",     "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.14, "eta_head_ultra": 0.26, "lam_head_ultra": 0.45, "eta_head_fast": 0.36, "lam_head_fast": 0.130, "eta_head_slow": 0.16, "lam_head_slow": 0.012, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
        {"name": "ttt_lmlp_2ts_c512",      "enabled": True, "scope": "last_mlp_head", "ptr_static_h": True, "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_trunk": 0.0008, "lam_trunk": 0.025, "max_rel_trunk": 0.055, "eta_head_ultra": 0.00, "eta_head_fast": 0.38, "lam_head_fast": 0.110, "eta_head_slow": 0.15, "lam_head_slow": 0.010, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
        {"name": "ttt_lmlp_2ts_c256_xlow", "enabled": True, "scope": "last_mlp_head", "ptr_static_h": True, "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_trunk": 0.0010, "lam_trunk": 0.015, "max_rel_trunk": 0.050, "eta_head_ultra": 0.00, "eta_head_fast": 0.16, "lam_head_fast": 0.085, "eta_head_slow": 0.06, "lam_head_slow": 0.006, "max_row_step": 0.25, "max_rel_head": 0.22, "c_min": 128, "c_max": 256},
        {"name": "ttt_lmlp_2ts_c512_xlow", "enabled": True, "scope": "last_mlp_head", "ptr_static_h": True, "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_trunk": 0.0012, "lam_trunk": 0.012, "max_rel_trunk": 0.055, "eta_head_ultra": 0.00, "eta_head_fast": 0.18, "lam_head_fast": 0.095, "eta_head_slow": 0.07, "lam_head_slow": 0.008, "max_row_step": 0.25, "max_rel_head": 0.22, "c_min": 256, "c_max": 512},
        {"name": "ttt_lmlp_3ts_c512_conj", "enabled": True, "scope": "last_mlp_head", "ptr_static_h": True, "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.14, "eta_trunk": 0.0008, "lam_trunk": 0.025, "max_rel_trunk": 0.055, "eta_head_ultra": 0.26, "lam_head_ultra": 0.45, "eta_head_fast": 0.36, "lam_head_fast": 0.130, "eta_head_slow": 0.16, "lam_head_slow": 0.012, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
        {"name": "ttt_lmlp_2ts_c512_sdec", "enabled": True, "scope": "last_mlp_head", "ptr_static_h": True, "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.00, "eta_trunk": 0.0025, "lam_trunk": 0.010, "max_rel_trunk": 0.080, "eta_head_ultra": 0.00, "eta_head_fast": 0.38, "lam_head_fast": 0.110, "eta_head_slow": 0.15, "lam_head_slow": 0.010, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
        {"name": "ttt_lmlp_3ts_c512_sdec", "enabled": True, "scope": "last_mlp_head", "ptr_static_h": True, "spherical_head": True, "per_row_rms": True, "conj_alpha": 0.14, "eta_trunk": 0.0025, "lam_trunk": 0.010, "max_rel_trunk": 0.080, "eta_head_ultra": 0.26, "lam_head_ultra": 0.45, "eta_head_fast": 0.36, "lam_head_fast": 0.130, "eta_head_slow": 0.16, "lam_head_slow": 0.012, "max_row_step": 0.35, "max_rel_head": 0.30, "c_min": 256, "c_max": 512},
    ]

    best_ttt_cfg = {"enabled": False}
    best_ttt_bpb = best_base_bpb
    best_ttt_name = "none"
    cand_scores = {}
    for cfg in fast_cands:
        bc, ac, _, _, dt_s = FP2._eval_holdout_ttt(
            model,
            rope,
            holdout_local,
            eos_id,
            eot_id,
            role_tbl,
            delim_ids,
            cfg,
            head_fisher,
            tc_open,
            tc_close,
            ptr_eot,
            tok_blen,
            device,
            ptr=None,
            precomputed=pre_last_mlp,
            bij_lut=bij_lut,
        )
        cand_scores[cfg["name"]] = round(bc, 6)
        if rank == 0:
            print(f"[ens:{m_name}] {cfg['name']}: {bc:.5f} (delta={bc - best_base_bpb:+.5f}, {dt_s:.1f}s)", flush=True)
        if math.isfinite(bc) and bc < best_ttt_bpb - 0.00015:
            best_ttt_bpb = bc
            best_ttt_cfg = {k: v for k, v in cfg.items() if k != "name"}
            best_ttt_name = cfg["name"]

    del pre_last_mlp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    L = len(model.layers)
    n_top = min(4, L - (L // 2))
    if not skip_top4_ttt and n_top >= 2:
        split_layer = L - n_top
        pre_top = []
        with torch.no_grad():
            for arr in holdout_local:
                seq = torch.from_numpy(arr).to(device)
                cu, mx_l, pos_ids, doc_keep = M.doc_boundaries_and_pos(seq.unsqueeze(0), eos_id=eos_id)
                cos = rope[0].index_select(0, pos_ids)
                sin = rope[1].index_select(0, pos_ids)
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sink_local = (~doc_keep) | (seq == eot_id) if eot_id >= 0 else (~doc_keep)
                x_sp, x0, enc_skips, dk_f, lp_f, sg, sl = model.hidden_prefix(
                    seq, cos, sin, doc_keep, cu, max(1, mx_l), split_layer, log_pos=log_pos, sink_local=sink_local
                )
                pre_top.append({
                    "x_split": x_sp.detach(),
                    "x0": x0.detach(),
                    "enc_skips": [s.detach() for s in enc_skips],
                    "dk_flat": dk_f,
                    "lp_flat": lp_f,
                    "sink_global": sg,
                    "sink_loc": sl,
                })
        top_cands = [
            {"name": f"ttt_top{n_top}_sph_low", "enabled": True, "scope": "top_mlp_o_head", "n_top": n_top, "spherical_head": True, "conj_alpha": 0.25, "eta_trunk": 0.00040, "eta_head_fast": 0.0018, "lam_head_fast": 0.08, "eta_head_slow": 0.0007, "lam_head_slow": 0.005, "lam_trunk": 0.015, "max_rel_trunk": 0.035, "max_row_step": 0.025, "max_rel_head": 0.12, "c_min": 256, "c_max": 512},
            {"name": f"ttt_top{n_top}_sph_med", "enabled": True, "scope": "top_mlp_o_head", "n_top": n_top, "spherical_head": True, "conj_alpha": 0.25, "eta_trunk": 0.00065, "eta_head_fast": 0.0024, "lam_head_fast": 0.08, "eta_head_slow": 0.0010, "lam_head_slow": 0.005, "lam_trunk": 0.020, "max_rel_trunk": 0.045, "max_row_step": 0.028, "max_rel_head": 0.13, "c_min": 256, "c_max": 512},
        ]
        for cfg in top_cands:
            bc, ac, _, _, dt_s = FP2._eval_holdout_ttt(
                model,
                rope,
                holdout_local,
                eos_id,
                eot_id,
                role_tbl,
                delim_ids,
                cfg,
                head_fisher,
                tc_open,
                tc_close,
                ptr_eot,
                tok_blen,
                device,
                ptr=None,
                precomputed=pre_top,
                bij_lut=bij_lut,
            )
            cand_scores[cfg["name"]] = round(bc, 6)
            if rank == 0:
                print(f"[ens:{m_name}] {cfg['name']}: {bc:.5f} (delta={bc - best_base_bpb:+.5f}, {dt_s:.1f}s)", flush=True)
            if math.isfinite(bc) and bc < best_ttt_bpb - 0.0008:
                best_ttt_bpb = bc
                best_ttt_cfg = {k: v for k, v in cfg.items() if k != "name"}
                best_ttt_name = cfg["name"]
        del pre_top
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return best_ttt_cfg, {
        "raw_bpb": round(b_raw, 6),
        "swa_bpb": round(b_swa, 6) if math.isfinite(b_swa) else None,
        "swa_hb_bpb": round(b_hb, 6) if math.isfinite(b_hb) else None,
        "swa_hb50_bpb": round(b_hb50, 6) if math.isfinite(b_hb50) else None,
        "swa_mode": swa_mode,
        "use_swa": use_swa,
        "base_bpb": round(best_base_bpb, 6),
        "best_ttt_name": best_ttt_name,
        "best_ttt_bpb": round(best_ttt_bpb, 6),
        "ttt_gain": round(best_base_bpb - best_ttt_bpb, 6),
        "cand_scores": cand_scores,
        "cal_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _calibrate_ensemble_mix(
    models: list,
    ropes: list,
    head_fishers: list,
    ttt_cfgs: list,
    holdout_docs_np,
    eos_id: int,
    eot_id: int,
    tc_open: int,
    tc_close: int,
    ptr_eot: int,
    tok_blen: torch.Tensor,
    role_tbl,
    delim_ids,
    bij_lut,
    device,
    max_len: int,
):
    """Exact causal N-member ensemble weight/temperature/mode selection on unseen-repo holdout docs."""
    rank, world = FP2._dist_info()
    inv_ln2 = 1.0 / math.log(2.0)
    n_m = len(models)

    # Single-member anchors first (indices 0 .. n_m - 1)
    grid = []
    for i in range(n_m):
        w = [0.0] * n_m
        w[i] = 1.0
        grid.append({"name": f"m{i}_only", "mix_mode": "prob", "weights": w, "temps": [1.0] * n_m})

    # Simplex weight candidates
    simplex_ws = []
    if n_m == 2:
        for w0 in (0.35, 0.45, 0.50, 0.55, 0.65):
            simplex_ws.append([w0, round(1.0 - w0, 4)])
        logit_ws = [[0.40, 0.60], [0.50, 0.50], [0.60, 0.40]]
    elif n_m == 3:
        simplex_ws.append([round(1.0 / 3.0, 5)] * 3)
        for a in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            for b in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
                c = round(1.0 - a - b, 4)
                if 0.149 <= c <= 0.501:
                    simplex_ws.append([a, b, c])
        # Deduplicate while preserving order
        seen_w = set()
        uniq_ws = []
        for w in simplex_ws:
            key = tuple(int(round(x * 1000)) for x in w)
            if key not in seen_w:
                seen_w.add(key)
                uniq_ws.append(w)
        simplex_ws = uniq_ws
        logit_ws = [
            [round(1.0 / 3.0, 5)] * 3,
            [0.40, 0.30, 0.30],
            [0.30, 0.40, 0.30],
            [0.30, 0.30, 0.40],
        ]
    else:
        simplex_ws.append([1.0 / n_m] * n_m)
        logit_ws = [[1.0 / n_m] * n_m]

    for w in simplex_ws:
        w_tag = "_".join(str(int(round(x * 100))) for x in w)
        for temp in (0.95, 1.00, 1.05):
            grid.append({
                "name": f"prob_w{w_tag}_t{int(round(temp * 100))}",
                "mix_mode": "prob",
                "weights": list(w),
                "temps": [temp] * n_m,
            })
    for w in logit_ws:
        w_tag = "_".join(str(int(round(x * 100))) for x in w)
        grid.append({
            "name": f"logit_w{w_tag}_t100",
            "mix_mode": "logit",
            "weights": list(w),
            "temps": [1.0] * n_m,
        })

    n_grid = len(grid)
    bits_acc = [0.0] * n_grid
    bytes_tot = 0.0
    local_docs = FP2._shard_balanced(holdout_docs_np, rank, world, max_len=max_len)

    for arr in local_docs:
        seq_np = np.asarray(arr[:max_len], dtype=np.int64)
        if seq_np.size < 64:
            continue
        seq = torch.from_numpy(seq_np).to(device)
        q_idx = PV2.call_positions(seq, tc_open, tc_close, ptr_eot)
        valid_q = q_idx[q_idx < seq.numel() - 1]
        if valid_q.numel() == 0:
            continue
        tgt_q = seq[valid_q + 1]
        doc_bytes = float(tok_blen.index_select(0, tgt_q).sum().item())
        if doc_bytes <= 0.0:
            continue
        bytes_tot += doc_bytes

        # Extract ONLY valid_q rows ([nq, V]) from each member -> tiny VRAM!
        q_logits = []
        for m_idx in range(n_m):
            _, logits_m = _member_forward_doc(
                models[m_idx],
                ropes[m_idx],
                seq,
                eos_id,
                eot_id,
                role_tbl,
                delim_ids,
                ttt_cfgs[m_idx],
                head_fishers[m_idx],
                bij_lut,
            )
            q_logits.append(logits_m.index_select(0, valid_q).float())
            del logits_m

        # Precompute target log-probs for prob-mode mixtures? Even better:
        # In prob-mode, log(sum_m w_m p_m(y)) depends ONLY on lp_m(y) at tgt_q!!
        # That makes scoring 100+ prob-mode simplex points take < 1ms total!
        lp_tgt_cache = {}
        lp_full_cache = {}
        for m_idx in range(n_m):
            for temp in (0.95, 1.00, 1.05):
                lp_full = F.log_softmax(q_logits[m_idx] / temp, dim=-1)
                lp_tgt_cache[(m_idx, temp)] = lp_full.gather(1, tgt_q[:, None]).squeeze(1)
                if temp == 1.00:
                    lp_full_cache[m_idx] = lp_full
                else:
                    del lp_full
        del q_logits

        for g_idx, gcfg in enumerate(grid):
            ws = gcfg["weights"]
            ts = gcfg["temps"]
            if gcfg["mix_mode"] == "logit":
                acc = None
                for m_idx in range(n_m):
                    wi = float(ws[m_idx])
                    if wi <= 1e-9:
                        continue
                    term = wi * lp_full_cache[m_idx]
                    acc = term if acc is None else (acc + term)
                lp_mix = F.log_softmax(acc, dim=-1)
                nll = -lp_mix.gather(1, tgt_q[:, None]).squeeze(1)
            else:
                acc = None
                for m_idx in range(n_m):
                    wi = float(ws[m_idx])
                    if wi <= 1e-9:
                        continue
                    term = lp_tgt_cache[(m_idx, float(ts[m_idx]))] + math.log(wi)
                    acc = term if acc is None else torch.logaddexp(acc, term)
                nll = -acc
            bits_acc[g_idx] += float(nll.sum().item()) * inv_ln2
        del lp_tgt_cache, lp_full_cache

    reduced = FP2._allreduce_sum_f64(bits_acc + [bytes_tot], device)
    raw_tot_bytes = float(reduced[-1])
    if raw_tot_bytes <= 0.0:
        unif = [1.0 / n_m] * n_m
        return (
            {"mix_mode": "prob", "weights": unif, "temps": [1.0] * n_m, "name": "uniform_fallback"},
            {"best_single_bpb": float("nan"), "best_name": "uniform_fallback", "best_bpb": float("nan"), "gain_vs_best_single": 0.0, "top5_scores": {}},
        )
    tot_bytes = raw_tot_bytes
    grid_bpb = [reduced[i] / tot_bytes for i in range(n_grid)]
    best_i = int(np.argmin(grid_bpb))
    single_bpbs = [grid_bpb[i] for i in range(n_m)]
    best_single = min(single_bpbs)
    best_cfg = {
        "mix_mode": grid[best_i]["mix_mode"],
        "weights": list(grid[best_i]["weights"]),
        "temps": list(grid[best_i]["temps"]),
        "name": grid[best_i]["name"],
    }
    if rank == 0:
        singles_str = " ".join(f"m{i}={single_bpbs[i]:.5f}" for i in range(n_m))
        print(
            f"[ens:mix] {singles_str} "
            f"best={best_cfg['name']}:{grid_bpb[best_i]:.5f} "
            f"(gain_vs_best_single={best_single - grid_bpb[best_i]:+.5f})",
            flush=True,
        )
    rep = {f"m{i}_bpb": round(single_bpbs[i], 6) for i in range(n_m)}
    rep.update({
        "best_single_bpb": round(best_single, 6),
        "best_name": best_cfg["name"],
        "best_bpb": round(grid_bpb[best_i], 6),
        "gain_vs_best_single": round(best_single - grid_bpb[best_i], 6),
        "top5_scores": {
            grid[i]["name"]: round(grid_bpb[i], 6)
            for i in np.argsort(grid_bpb)[:5]
        },
    })
    return best_cfg, rep


def _fit_ensemble_pointer_distributed(
    models: list,
    ropes: list,
    head_fishers: list,
    ttt_cfgs: list,
    ens_cfg: dict,
    tok,
    fit_docs_np,
    eos_id: int,
    eot_id: int,
    tc_open: int,
    tc_close: int,
    ptr_eot: int,
    role_tbl,
    delim_ids,
    bij_lut,
    device,
    kind: str = "v2",
    n_heads: int = 2,
    d_head: int = 64,
    gate_hidden: int = 64,
    epochs: int = 3,
    lr: float = 4e-3,
    weight_decay: float = 0.05,
    max_docs_per_rank: int = 12,
    max_len: int = 32768,
    pre_fit_cached=None,
    val_cached=None,
    tok_blen=None,
):
    """Fit SessionPointerV1/V2 (`d_model=sum(D_m)`) on exact ensemble residuals with decoupled WD & val early-stopping."""
    rank, world = FP2._dist_info()
    d_total = sum(int(m.c["hidden"]) for m in models)
    if kind == "v1":
        canon, emit = PV2.canon_and_emissions_v1(tok)
        ptr = PV2.SessionPointerV1(d_total, canon, emit).to(device)
    else:
        canon, emit = PV2.canon_and_emissions_v2(tok)
        ptr = PV2.SessionPointerV2(
            d_total, canon, emit, n_heads=n_heads, d_head=d_head, gate_hidden=gate_hidden
        ).to(device)

    if FP2._is_dist():
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)

    if pre_fit_cached is not None:
        cached = pre_fit_cached
    else:
        local_docs = FP2._shard_balanced(fit_docs_np, rank, world, max_len=max_len)[:max_docs_per_rank]
        n_local = len(local_docs)
        if FP2._is_dist():
            t_min = torch.tensor([n_local], dtype=torch.int64, device=device)
            dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
            n_use = int(t_min.item())
        else:
            n_use = n_local
        local_docs = local_docs[:n_use]
        if n_use == 0:
            ptr.eval()
            return ptr

        weights = ens_cfg["weights"]
        temps = ens_cfg["temps"]
        mix_mode = ens_cfg["mix_mode"]
        cached = []
        for arr in local_docs:
            seq_np = np.asarray(arr[:max_len], dtype=np.int64)
            if seq_np.size < 64:
                continue
            seq = torch.from_numpy(seq_np).to(device)
            q_idx = PV2.call_positions(seq, tc_open, tc_close, ptr_eot)
            q_idx = q_idx[q_idx < seq.numel() - 1]
            if q_idx.numel() < 16:
                continue
            with torch.no_grad():
                h_list = []
                l_q_list = []
                for m_idx in range(len(models)):
                    hm, lm = _member_forward_doc(
                        models[m_idx],
                        ropes[m_idx],
                        seq,
                        eos_id,
                        eot_id,
                        role_tbl,
                        delim_ids,
                        ttt_cfgs[m_idx],
                        head_fishers[m_idx],
                        bij_lut,
                    )
                    h_list.append(hm)
                    l_q_list.append(lm.index_select(0, q_idx).float())
                    del lm
                h_ens = M.combine_member_hiddens(h_list)
                del h_list
                ens_q = M.combine_member_logits(l_q_list, weights, temps, mix_mode=mix_mode)
                del l_q_list
                base_lp_q = F.log_softmax(ens_q, dim=-1)
                del ens_q
            cached.append((
                seq.cpu(),
                h_ens.detach().to(torch.bfloat16).cpu(),
                base_lp_q.detach().to(torch.bfloat16).cpu(),
                q_idx.cpu(),
            ))

    if FP2._is_dist():
        t_c = torch.tensor([len(cached)], dtype=torch.int64, device=device)
        dist.all_reduce(t_c, op=dist.ReduceOp.MIN)
        n_cached = int(t_c.item())
    else:
        n_cached = len(cached)
    if n_cached == 0:
        ptr.eval()
        return ptr
    cached = cached[:n_cached]

    decay_p = [p for p in ptr.parameters() if p.ndim >= 2]
    nodecay_p = [p for p in ptr.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
    )

    @torch.no_grad()
    def _eval_val_cached():
        if not val_cached or tok_blen is None:
            return float("inf")
        ptr.eval()
        tot_nll = 0.0
        tot_bytes = 0.0
        for seq_c, h_c, lp_c, q_c in val_cached:
            seq = seq_c.to(device)
            h = h_c.to(device)
            base_lp_q = lp_c.to(device).float()
            q_idx = q_c.to(device)
            tgt = seq[q_idx + 1]
            if isinstance(ptr, PV2.SessionPointerV2):
                mixed_lp = ptr.forward_positions(h, seq, base_lp_q, q_idx, chunk=256, base_lp_is_indexed=True, eos_id=eos_id)
            else:
                mixed_lp = ptr.forward_positions(h, seq, base_lp_q, q_idx, chunk=256, base_lp_is_indexed=True)
            tot_nll += float(F.nll_loss(mixed_lp, tgt, reduction="sum").item())
            tot_bytes += float(tok_blen[tgt].sum().item())
        if FP2._is_dist():
            st = torch.tensor([tot_nll, tot_bytes], dtype=torch.float64, device=device)
            dist.all_reduce(st, op=dist.ReduceOp.SUM)
            tot_nll, tot_bytes = float(st[0].item()), float(st[1].item())
        ptr.train()
        if tot_bytes <= 0.0:
            return float("inf")
        return tot_nll / (tot_bytes * math.log(2.0))

    total_steps = max(1, epochs * n_cached)
    step = 0
    best_val_bpb = _eval_val_cached()
    best_sd = {k: v.detach().cpu().clone() for k, v in ptr.state_dict().items()} if math.isfinite(best_val_bpb) else None
    ptr.train()
    for ep in range(epochs):
        order = list(range(n_cached))
        if ep > 0:
            order = order[::-1]
        for idx in order:
            step += 1
            prog = float(step - 1) / float(max(1, total_steps - 1))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            seq_c, h_c, lp_c, q_c = cached[idx]
            seq = seq_c.to(device)
            h = h_c.to(device)
            base_lp_q = lp_c.to(device).float()
            q_idx = q_c.to(device)
            tgt = seq[q_idx + 1]

            opt.zero_grad(set_to_none=True)
            nq = int(q_idx.numel())
            for qb0 in range(0, nq, 1024):
                qb1 = min(nq, qb0 + 1024)
                if isinstance(ptr, PV2.SessionPointerV2):
                    mixed_lp = ptr.forward_positions(
                        h, seq, base_lp_q[qb0:qb1], q_idx[qb0:qb1], chunk=256, base_lp_is_indexed=True, eos_id=eos_id
                    )
                else:
                    mixed_lp = ptr.forward_positions(
                        h, seq, base_lp_q[qb0:qb1], q_idx[qb0:qb1], chunk=256, base_lp_is_indexed=True
                    )
                loss = F.nll_loss(mixed_lp, tgt[qb0:qb1], reduction="sum") / float(max(1, nq))
                loss.backward()

            if FP2._is_dist():
                for p in ptr.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(ptr.parameters(), 1.0)
            opt.step()

        vb = _eval_val_cached()
        if math.isfinite(vb) and vb < best_val_bpb:
            best_val_bpb = vb
            best_sd = {k: v.detach().cpu().clone() for k, v in ptr.state_dict().items()}

    if best_sd is not None:
        ptr.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    ptr.eval()
    return ptr


@torch.no_grad()
def _ensemble_doc_logits(
    models: list,
    ropes: list,
    head_fishers: list,
    ttt_cfgs: list,
    ens_cfg: dict,
    seq: torch.Tensor,
    eos_id: int,
    eot_id: int,
    role_tbl,
    delim_ids,
    bij_lut,
    need_h: bool = True,
):
    """Memory-lean in-place log-prob accumulation across N ensemble members."""
    n_m = len(models)
    weights = ens_cfg["weights"]
    temps = ens_cfg["temps"]
    mix_mode = str(ens_cfg.get("mix_mode", "prob"))
    w_sum = sum(max(0.0, float(w)) for w in weights)
    w_norm = [max(1e-9, float(w)) / max(1e-9, w_sum) for w in weights]
    log_w = [math.log(w) for w in w_norm]

    h_list = []
    out = None
    T = int(seq.numel())
    for m_idx in range(n_m):
        hm, lm = _member_forward_doc(
            models[m_idx],
            ropes[m_idx],
            seq,
            eos_id,
            eot_id,
            role_tbl,
            delim_ids,
            ttt_cfgs[m_idx],
            head_fishers[m_idx],
            bij_lut,
        )
        if need_h:
            h_list.append(hm)
        else:
            del hm
        ti = float(temps[m_idx])
        if n_m == 1:
            out = lm.float() if abs(ti - 1.0) < 1e-6 else (lm.float() / ti)
            del lm
            continue
        if out is None:
            out = torch.empty((T, lm.shape[1]), dtype=torch.float32, device=lm.device)
        for s0 in range(0, T, 4096):
            s1 = min(T, s0 + 4096)
            li = lm[s0:s1].float()
            if abs(ti - 1.0) > 1e-6:
                li = li / ti
            lpi = F.log_softmax(li, dim=-1)
            if mix_mode == "logit":
                term = lpi * w_norm[m_idx]
                out[s0:s1] = term if m_idx == 0 else (out[s0:s1] + term)
            else:
                term = lpi + log_w[m_idx]
                out[s0:s1] = term if m_idx == 0 else torch.logaddexp(out[s0:s1], term)
        del lm
    return out, h_list


@torch.no_grad()
def _eval_ensemble_with_ptr(
    models: list,
    ropes: list,
    head_fishers: list,
    ttt_cfgs: list,
    ens_cfg: dict,
    ptr,
    holdout_docs_np,
    eos_id: int,
    eot_id: int,
    tc_open: int,
    tc_close: int,
    ptr_eot: int,
    tok_blen: torch.Tensor,
    role_tbl,
    delim_ids,
    bij_lut,
    device,
    max_len: int,
    rc_bonus=None,
    tok=None,
):
    rank, world = FP2._dist_info()
    cb = cby = ab = aby = 0.0
    need_h = ptr is not None and tc_open >= 0
    for arr in FP2._shard_balanced(holdout_docs_np, rank, world, max_len=max_len):
        seq_np = np.asarray(arr[:max_len], dtype=np.int64)
        if seq_np.size < 64:
            continue
        seq = torch.from_numpy(seq_np).to(device)
        q_idx = PV2.call_positions(seq, tc_open, tc_close, ptr_eot)
        out, h_list = _ensemble_doc_logits(
            models, ropes, head_fishers, ttt_cfgs, ens_cfg, seq,
            eos_id, eot_id, role_tbl, delim_ids, bij_lut, need_h=need_h,
        )
        if need_h:
            h_ens = M.combine_member_hiddens(h_list)
            del h_list
            out = PV2.apply_pointer_to_logits(ptr, h_ens, seq, out, tc_open, tc_close, ptr_eot, eos_id=eos_id)
            del h_ens
        if rc_bonus is not None and tok is not None:
            import rendercopy_v2 as RC2

            out = RC2.apply_bonus(seq_np.tolist(), tok, out, rc_bonus, eos_id=eos_id)
        d_cb, d_cby, d_ab, d_aby = FP2._score_doc_logits(out, seq, q_idx, tok_blen)
        del out
        cb += d_cb
        cby += d_cby
        ab += d_ab
        aby += d_aby
    cb, cby, ab, aby = FP2._allreduce_sum_f64([cb, cby, ab, aby], device)
    call_bpb = cb / max(1.0, cby) if cby > 0 else float("nan")
    all_bpb = ab / max(1.0, aby) if aby > 0 else float("nan")
    return call_bpb, all_bpb


def _fit_rendercopy_v2_distributed(
    models: list,
    ropes: list,
    head_fishers: list,
    ttt_cfgs: list,
    ens_cfg: dict,
    ptr,
    tok,
    fit_docs_np,
    eos_id: int,
    eot_id: int,
    tc_open: int,
    tc_close: int,
    ptr_eot: int,
    role_tbl,
    delim_ids,
    bij_lut,
    device,
    epochs: int = 16,
    lr: float = 1.5e-2,
    weight_decay: float = 1e-4,
    max_docs_per_rank: int = 16,
    max_len: int = 32768,
):
    """Fit 577-param RenderCopyV2 Bonus head strictly on top of ensemble + pointer post-logits.

    Uses the exact closed-form NLL identity for distinct top-K candidates:
      log Z' - log Z = log(1 + sum_{k: good} exp(b_k))
      lp'(tgt) = (logaddexp(lp_tgt, b_{k*}) if tgt == c_{k*} else lp_tgt) - (log Z' - log Z)
    so training takes <1s over all unseen-repo docs with <5MB memory!
    """
    import rendercopy_v2 as RC2

    rank, world = FP2._dist_info()
    net = RC2.Bonus().to(device)
    if FP2._is_dist():
        for p in net.parameters():
            dist.broadcast(p.data, src=0)

    local_docs = FP2._shard_balanced(fit_docs_np, rank, world, max_len=max_len)[:max_docs_per_rank]
    need_h = ptr is not None and tc_open >= 0
    f_list, lpt_list, midx_list, good_list = [], [], [], []
    with torch.no_grad():
        for arr in local_docs:
            seq_np = np.asarray(arr[:max_len], dtype=np.int64)
            if seq_np.size < 64:
                continue
            pos, cc, ff = RC2.candidates(seq_np.tolist(), tok, eos_id=eos_id)
            if len(pos) == 0:
                continue
            valid = pos < (seq_np.size - 1)
            pos = pos[valid]
            cc = cc[valid]
            ff = ff[valid]
            if len(pos) == 0:
                continue

            seq = torch.from_numpy(seq_np).to(device)
            out, h_list = _ensemble_doc_logits(
                models, ropes, head_fishers, ttt_cfgs, ens_cfg, seq,
                eos_id, eot_id, role_tbl, delim_ids, bij_lut, need_h=need_h,
            )
            if need_h:
                h_ens = M.combine_member_hiddens(h_list)
                del h_list
                out = PV2.apply_pointer_to_logits(ptr, h_ens, seq, out, tc_open, tc_close, ptr_eot, eos_id=eos_id)
                del h_ens

            z = torch.as_tensor(pos, dtype=torch.long, device=device)
            c = torch.as_tensor(cc, dtype=torch.long, device=device)
            f = torch.as_tensor(ff, dtype=torch.float32, device=device)
            tgt = seq.index_select(0, z + 1)

            for s0 in range(0, int(z.numel()), 1024):
                s1 = min(int(z.numel()), s0 + 1024)
                rows = out.index_select(0, z[s0:s1]).float()
                cs = c[s0:s1]
                fs = f[s0:s1]
                ts = tgt[s0:s1]
                f_en, lse, _ = RC2.enrich(rows, cs, fs)
                lp_tgt = rows.gather(1, ts[:, None]).squeeze(1) - lse.squeeze(1)
                good = fs[:, :, 0] != 0.0
                hit = (cs == ts[:, None]) & good
                has_hit = hit.any(dim=1)
                hit_k = hit.to(torch.long).argmax(dim=1)
                hit_k = torch.where(has_hit, hit_k, torch.full_like(hit_k, -1))
                f_list.append(f_en.detach().cpu())
                lpt_list.append(lp_tgt.detach().cpu())
                midx_list.append(hit_k.detach().cpu())
                good_list.append(good.detach().cpu())
            del out

    n_local = sum(int(x.shape[0]) for x in f_list)
    if FP2._is_dist():
        t_tot = torch.tensor([n_local], dtype=torch.int64, device=device)
        dist.all_reduce(t_tot, op=dist.ReduceOp.SUM)
        n_global = int(t_tot.item())
    else:
        n_global = n_local
    if n_global == 0:
        net.eval()
        return net

    if n_local > 0:
        F_all = torch.cat(f_list, dim=0).to(device)
        LPT_all = torch.cat(lpt_list, dim=0).to(device)
        MIDX_all = torch.cat(midx_list, dim=0).to(device)
        GOOD_all = torch.cat(good_list, dim=0).to(device)
    else:
        F_all = torch.zeros((0, RC2.K, RC2.NF + 2), dtype=torch.float32, device=device)
        LPT_all = torch.zeros((0,), dtype=torch.float32, device=device)
        MIDX_all = torch.zeros((0,), dtype=torch.long, device=device)
        GOOD_all = torch.zeros((0, RC2.K), dtype=torch.bool, device=device)
    del f_list, lpt_list, midx_list, good_list

    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay)
    net.train()
    n_steps = max(1, epochs * 4)
    bsz = max(256, (max(1, n_local) + 3) // 4)
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(n_local, device=device) if n_local > 0 else None
        for mb in range(4):
            step += 1
            prog = float(step - 1) / float(max(1, n_steps - 1))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            if n_local > 0:
                lo = (mb * bsz) % n_local
                idx = perm[lo : min(n_local, lo + bsz)]
                if idx.numel() == 0:
                    idx = perm[: min(n_local, bsz)]
                f_b = F_all.index_select(0, idx)
                lpt_b = LPT_all.index_select(0, idx)
                midx_b = MIDX_all.index_select(0, idx)
                good_b = GOOD_all.index_select(0, idx)
                b = net(f_b)  # [N, K], masked to -80 where not good
                # Exact log(1 + sum_{k: good} exp(b_k))
                b_masked = b.masked_fill(~good_b, -1e9)
                zero = torch.zeros((b.shape[0], 1), dtype=torch.float32, device=device)
                log_z_ratio = torch.logsumexp(torch.cat([zero, b_masked], dim=1), dim=1)
                has_hit = midx_b >= 0
                safe_k = midx_b.clamp(min=0)
                b_hit = b.gather(1, safe_k[:, None]).squeeze(1)
                num = torch.where(has_hit, torch.logaddexp(lpt_b, b_hit), lpt_b)
                nll = -(num - log_z_ratio)
                loss = nll.sum() / float(max(1, idx.numel()))
                loss.backward()
            else:
                (sum(p.sum() for p in net.parameters()) * 0.0).backward()

            if FP2._is_dist():
                for p in net.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

    net.eval()
    return net


def run_ensemble_post_suite(
    member_entries: list,
    tok,
    holdout_docs_np,
    ptr_fit_docs_np,
    train_docs_np,
    eos_id: int,
    eot_id: int,
    device,
    max_len: int = 32768,
    ptr_max_docs_per_rank: int = 22,
    ptr_epochs: int = 4,
    skip_top4_ttt: bool = False,
):
    """Full unseen-repo post-training suite for an N-architecture ensemble."""
    t0 = time.perf_counter()
    rank, world = FP2._dist_info()
    V = int(member_entries[0]["model"].c["vocab"])
    cfg_bos = int(member_entries[0]["model"].c.get("bos_id", M.BOS_ID))
    tok_blen = FP2._build_tok_byte_lens(tok, V).to(device)
    tc_open = tok.token_to_id("<tool_call>")
    tc_close = tok.token_to_id("</tool_call>")
    ptr_eot = tok.token_to_id("<|eot_id|>")
    tc_open = -1 if tc_open is None else int(tc_open)
    tc_close = -1 if tc_close is None else int(tc_close)
    ptr_eot = -1 if ptr_eot is None else int(ptr_eot)

    role_tbl = TT.build_ttt_role_table(tok, eos_id, cfg_bos)
    delim_ids = TT.build_ttt_delim_set(tok, eos_id)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(tok, V)
    bij_lut = (
        torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    )

    models = []
    ropes = []
    head_fishers = []
    ttt_cfgs = []
    member_reports = []

    for ent in member_entries:
        m = ent["model"].to(device)
        m.eval()
        r_dim = int(m.c.get("rope_dim", m.c["head_dim"] // 2))
        rope = M.rope_tables(max_len, r_dim, float(m.c["rope_theta"]), device)
        hf = ent["head_fisher"].to(device) if ent["head_fisher"] is not None else None
        tcfg, mrep = _calibrate_member_swa_and_ttt(
            ent["name"],
            m,
            ent["swa_sd"],
            rope,
            hf,
            tok,
            holdout_docs_np,
            eos_id,
            eot_id,
            tc_open,
            tc_close,
            ptr_eot,
            tok_blen,
            role_tbl,
            delim_ids,
            bij_lut,
            device,
            max_len=max_len,
            skip_top4_ttt=skip_top4_ttt,
        )
        models.append(m)
        ropes.append(rope)
        head_fishers.append(hf)
        ttt_cfgs.append(tcfg)
        member_reports.append({"name": ent["name"], **mrep})

    ens_cfg, mix_report = _calibrate_ensemble_mix(
        models,
        ropes,
        head_fishers,
        ttt_cfgs,
        holdout_docs_np,
        eos_id,
        eot_id,
        tc_open,
        tc_close,
        ptr_eot,
        tok_blen,
        role_tbl,
        delim_ids,
        bij_lut,
        device,
        max_len=max_len,
    )

    best_ptr = None
    best_ptr_kind = "none"
    ptr_report = {"status": "skipped"}
    ens_base_bpb = float(mix_report["best_bpb"])
    cur_best_bpb = ens_base_bpb
    fit_src = ptr_fit_docs_np if (ptr_fit_docs_np is not None and len(ptr_fit_docs_np) >= 4) else train_docs_np
    if tc_open >= 0 and len(fit_src) > 0:
        t_p0 = time.perf_counter()

        @torch.no_grad()
        def _build_ptr_cache(docs_np, cap: int = 0):
            loc = FP2._shard_balanced(docs_np, rank, world, max_len=max_len)
            if cap > 0:
                loc = loc[:cap]
            if FP2._is_dist() and cap > 0:
                t_min = torch.tensor([len(loc)], dtype=torch.int64, device=device)
                dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
                loc = loc[: int(t_min.item())]
            w_e, t_e, mm_e = ens_cfg["weights"], ens_cfg["temps"], ens_cfg["mix_mode"]
            out_c = []
            for arr in loc:
                seq_np = np.asarray(arr[:max_len], dtype=np.int64)
                if seq_np.size < 64:
                    continue
                seq = torch.from_numpy(seq_np).to(device)
                q_idx = PV2.call_positions(seq, tc_open, tc_close, ptr_eot)
                q_idx = q_idx[q_idx < seq.numel() - 1]
                if q_idx.numel() < 16:
                    continue
                h_list, l_q_list = [], []
                for m_idx in range(len(models)):
                    hm, lm = _member_forward_doc(
                        models[m_idx], ropes[m_idx], seq, eos_id, eot_id,
                        role_tbl, delim_ids, ttt_cfgs[m_idx], head_fishers[m_idx], bij_lut,
                    )
                    h_list.append(hm)
                    l_q_list.append(lm.index_select(0, q_idx).float())
                    del lm
                h_ens = M.combine_member_hiddens(h_list)
                del h_list
                ens_q = M.combine_member_logits(l_q_list, w_e, t_e, mix_mode=mm_e)
                del l_q_list
                base_lp_q = F.log_softmax(ens_q, dim=-1)
                del ens_q
                out_c.append((
                    seq.cpu(),
                    h_ens.detach().to(torch.bfloat16).cpu(),
                    base_lp_q.detach().to(torch.bfloat16).cpu(),
                    q_idx.cpu(),
                ))
            return out_c

        shared_fit_cached = _build_ptr_cache(fit_src, cap=ptr_max_docs_per_rank)
        shared_val_cached = _build_ptr_cache(holdout_docs_np, cap=0)
        ptr_v1 = _fit_ensemble_pointer_distributed(
            models, ropes, head_fishers, ttt_cfgs, ens_cfg, tok, fit_src,
            eos_id, eot_id, tc_open, tc_close, ptr_eot, role_tbl, delim_ids, bij_lut, device,
            kind="v1", epochs=ptr_epochs, max_docs_per_rank=ptr_max_docs_per_rank, max_len=max_len,
            pre_fit_cached=shared_fit_cached, val_cached=shared_val_cached, tok_blen=tok_blen,
        )
        b_v1, _ = _eval_ensemble_with_ptr(
            models, ropes, head_fishers, ttt_cfgs, ens_cfg, ptr_v1, holdout_docs_np,
            eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, role_tbl, delim_ids, bij_lut, device, max_len=max_len,
        )
        ptr_v2 = _fit_ensemble_pointer_distributed(
            models, ropes, head_fishers, ttt_cfgs, ens_cfg, tok, fit_src,
            eos_id, eot_id, tc_open, tc_close, ptr_eot, role_tbl, delim_ids, bij_lut, device,
            kind="v2", epochs=ptr_epochs, max_docs_per_rank=ptr_max_docs_per_rank, max_len=max_len,
            pre_fit_cached=shared_fit_cached, val_cached=shared_val_cached, tok_blen=tok_blen,
        )
        del shared_fit_cached, shared_val_cached
        b_v2, _ = _eval_ensemble_with_ptr(
            models, ropes, head_fishers, ttt_cfgs, ens_cfg, ptr_v2, holdout_docs_np,
            eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, role_tbl, delim_ids, bij_lut, device, max_len=max_len,
        )
        cand_best = ens_base_bpb
        if math.isfinite(b_v1) and b_v1 < cand_best - 1e-4:
            cand_best = b_v1
            best_ptr = ptr_v1
            best_ptr_kind = "v1"
        if math.isfinite(b_v2) and b_v2 < cand_best - 1e-4:
            cand_best = b_v2
            best_ptr = ptr_v2
            best_ptr_kind = "v2"
        cur_best_bpb = cand_best
        ptr_report = {
            "fit_source": "unseen_singleton_repos" if (fit_src is ptr_fit_docs_np) else "train_docs",
            "ens_no_ptr_bpb": round(ens_base_bpb, 6),
            "ens_ptr_v1_bpb": round(b_v1, 6),
            "ens_ptr_v2_bpb": round(b_v2, 6),
            "selected": best_ptr_kind,
            "final_bpb": round(cand_best, 6),
            "ptr_gain": round(ens_base_bpb - cand_best, 6),
            "fit_s": round(time.perf_counter() - t_p0, 2),
        }
        if rank == 0:
            print(
                f"[ens:ptr] base={ens_base_bpb:.5f} v1={b_v1:.5f} v2={b_v2:.5f} "
                f"-> selected={best_ptr_kind} (final={cand_best:.5f})",
                flush=True,
            )

    best_rc_bonus = None
    rc_report = {"status": "skipped"}
    if tc_open >= 0 and len(fit_src) > 0:
        t_rc0 = time.perf_counter()
        rc_cand = _fit_rendercopy_v2_distributed(
            models, ropes, head_fishers, ttt_cfgs, ens_cfg, best_ptr, tok, fit_src,
            eos_id, eot_id, tc_open, tc_close, ptr_eot, role_tbl, delim_ids, bij_lut, device,
            max_docs_per_rank=ptr_max_docs_per_rank, max_len=max_len,
        )
        b_rc, _ = _eval_ensemble_with_ptr(
            models, ropes, head_fishers, ttt_cfgs, ens_cfg, best_ptr, holdout_docs_np,
            eos_id, eot_id, tc_open, tc_close, ptr_eot, tok_blen, role_tbl, delim_ids, bij_lut, device,
            max_len=max_len, rc_bonus=rc_cand, tok=tok,
        )
        accepted = bool(math.isfinite(b_rc) and b_rc < cur_best_bpb - 5e-5)
        if accepted:
            best_rc_bonus = rc_cand
            final_bpb = b_rc
        else:
            final_bpb = cur_best_bpb
        rc_report = {
            "pre_rc_bpb": round(cur_best_bpb, 6),
            "rc_bpb": round(b_rc, 6) if math.isfinite(b_rc) else None,
            "accepted": accepted,
            "rc_gain": round(cur_best_bpb - b_rc, 6) if math.isfinite(b_rc) else 0.0,
            "final_bpb": round(final_bpb, 6),
            "fit_s": round(time.perf_counter() - t_rc0, 2),
        }
        if rank == 0:
            print(
                f"[ens:rc2] pre={cur_best_bpb:.5f} post={b_rc:.5f} "
                f"(delta={b_rc - cur_best_bpb:+.5f}) accepted={accepted}",
                flush=True,
            )

    report = {
        "members": member_reports,
        "mix": mix_report,
        "pointer": ptr_report,
        "rendercopy_v2": rc_report,
        "total_suite_s": round(time.perf_counter() - t0, 2),
    }
    return models, ttt_cfgs, ens_cfg, best_ptr, best_ptr_kind, best_rc_bonus, report
