"""8-GPU Post-Training Calibration for `PostAttnSwiGLUTTT` + `MHSessionPointer`.

Strictly uses ONLY unseen-repo `/data/train` holdout sessions (zero `/data/dev` access):
  - `val_texts` (first 32 holdout docs): selects best `PostAttnSwiGLUTTT` config & validates `MHSessionPointer`
  - `fit_texts` (remaining 48 holdout docs): fits 4-head Multi-Role `MHSessionPointer` on post-TTT outputs
Prints a complete same-checkpoint ablation table: static -> head-only TTT -> SwiGLU-only TTT -> SwiGLU+Head TTT -> +MH-Pointer.
"""
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

import post_attn_ttt as TTT
import mh_pointer as MHP


def _extract_arg_positions_and_bytes(text: str, tok, ids_list: list, seq_len: int):
    """Extracts exact scored `tool_args` prediction positions `(pos, target=pos+1)` and UTF-8 bytes for window `[0:T]`."""
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans

    T = min(len(ids_list), int(seq_len))
    if T < 2:
        return np.zeros(0, dtype=np.int64), 0
    offs = tok.token_offsets(text)
    if len(offs) < T:
        return np.zeros(0, dtype=np.int64), 0
    a_sp = assistant_spans(text)
    tc_sp = tool_call_spans(text, a_sp)
    ta_sp = tool_args_spans(text, tc_sp)
    if not ta_sp:
        return np.zeros(0, dtype=np.int64), 0

    pos_list = []
    # Track which spans are covered by the truncated window [0:T] for exact BPB denominator
    max_char = offs[T - 1][1]
    arg_bytes = 0
    for s_c, e_c in ta_sp:
        if s_c >= max_char:
            break
        clip_e = min(e_c, max_char)
        if clip_e > s_c:
            arg_bytes += len(text[s_c:clip_e].encode("utf-8"))

    sp_idx = 0
    n_sp = len(ta_sp)
    for idx in range(T - 1):
        s_c, e_c = offs[idx + 1]
        if e_c <= s_c:
            continue
        end_c = e_c - 1
        while sp_idx < n_sp and ta_sp[sp_idx][1] <= end_c:
            sp_idx += 1
        if sp_idx < n_sp and ta_sp[sp_idx][0] <= end_c < ta_sp[sp_idx][1]:
            pos_list.append(idx)

    return np.asarray(pos_list, dtype=np.int64), int(arg_bytes)


def _eval_nll_at_pos(logits: torch.Tensor, ids_1d: torch.Tensor, arg_pos: torch.Tensor) -> float:
    if len(arg_pos) == 0:
        return 0.0
    lq = logits.index_select(0, arg_pos).float()
    tgt = ids_1d.index_select(0, arg_pos + 1)
    return float(F.cross_entropy(lq, tgt, reduction="sum").item())


@torch.no_grad()
def _forward_pre_last_mlp(model, rope, ids_1d: torch.Tensor, eos_id: int, eot_id: int):
    T = len(ids_1d)
    ids_2d = ids_1d.view(1, T)
    from model import doc_boundaries_and_pos

    cu, _, pos_r, dk_r = doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    cos_r = rope[0].index_select(0, pos_r)
    sin_r = rope[1].index_select(0, pos_r)
    lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
    sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
    return model.hidden(
        ids_1d, cos_r, sin_r, dk_r, cu, max(1, T),
        log_pos=lp_r, sink_local=sl_r, stop_before_last_mlp=True,
    )


def run_post_fit_pipeline(
    model,
    ctok,
    head_fisher: torch.Tensor,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    enable_ttt: bool = True,
    enable_pointer: bool = True,
    ptr_heads: int = 4,
    ptr_head_dim: int = 48,
    ptr_steps: int = 220,
    seed: int = 0,
    smoke_mode: bool = False,
):
    """Runs 8-GPU PostAttnSwiGLUTTT calibration + 4-head MHSessionPointer fitting + causality verification."""
    import model as M

    t0 = time.perf_counter()
    model.eval()
    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        eot_id = int(role_tbl.get("eot_id", -1))
    tc_open_id = int(role_tbl.get("tc_open", -1))
    tc_close_id = int(role_tbl.get("tc_close", -1))

    canon_np, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

    last_blk = model.layers[-1]
    assert last_blk.mlp_dim > 0, "PostAttnSwiGLUTTT requires mlp_dim > 0 on last layer"
    Wg0 = last_blk.w_gate.weight.detach()
    Wu0 = last_blk.w_up.weight.detach()
    Wd0 = last_blk.w_down.weight.detach()
    gp0 = last_blk.post_mlp_layernorm.detach()
    gf0 = model.norm.detach()
    Wh0 = model.lm_head.weight.detach()
    eps = float(model.c["eps"])

    # Strictly split holdout_texts into disjoint val (for TTT sweep & pointer eval) and fit (for pointer training)
    n_hold = len(holdout_texts)
    if n_hold > 1:
        perm = np.random.default_rng(int(seed) + 999).permutation(n_hold)
        holdout_texts = [holdout_texts[int(i)] for i in perm]
    if smoke_mode or n_hold <= 8:
        n_val = max(1, n_hold // 2)
    else:
        n_val = min(32, max(8, (n_hold * 2) // 5))
    val_texts = holdout_texts[:n_val]
    fit_texts = holdout_texts[n_val:] if n_hold > n_val else holdout_texts[:n_val]

    # ------------------------------------------------------------------
    # Step 1: Forward & cache (x_mid, h_mlp) for local val docs
    # ------------------------------------------------------------------
    val_cache = []
    for idx in range(rank, len(val_texts), world):
        txt = val_texts[idx]
        ids_full = ctok.encode(txt)
        if len(ids_full) < 4:
            continue
        T = min(len(ids_full), seq_len)
        ids_list = ids_full[:T]
        arg_pos_np, arg_bytes = _extract_arg_positions_and_bytes(txt, ctok, ids_list, seq_len)
        if len(arg_pos_np) == 0 or arg_bytes <= 0:
            continue
        ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
        with torch.no_grad():
            x_mid, h_mlp = _forward_pre_last_mlp(model, rope, ids_t, eos_id, eot_id)
        val_cache.append({
            "ids_list": ids_list,
            "ids": ids_t,
            "x_mid": x_mid,
            "h_mlp": h_mlp,
            "arg_pos": torch.from_numpy(arg_pos_np).to(device=device, dtype=torch.long),
            "arg_bytes": int(arg_bytes),
        })

    # ------------------------------------------------------------------
    # Step 2: Measure natural per-matrix SwiGLU gradient RMS across val docs
    # ------------------------------------------------------------------
    g_sum = torch.zeros(4, dtype=torch.float64, device=device)
    for item in val_cache:
        w_np, rst_np, _ = TTT.compute_causal_ttt_roles_and_weights(item["ids_list"], role_tbl)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        (sg, su, sd), cnt = TTT.measure_post_attn_grad_scales(
            item["x_mid"], item["h_mlp"], Wg0, Wu0, Wd0, gp0, gf0, Wh0,
            item["ids"], w_tgt, w_np, rst_np, eps=eps, chunk=dyn_chunk,
        )
        if cnt > 0:
            g_sum[0] += sg * sg * cnt
            g_sum[1] += su * su * cnt
            g_sum[2] += sd * sd * cnt
            g_sum[3] += cnt
    if use_ddp:
        dist.all_reduce(g_sum, op=dist.ReduceOp.SUM)
    tot_cnt = max(1.0, float(g_sum[3].item()))
    mlp_g_scale = [
        math.sqrt(max(float(g_sum[0].item()) / tot_cnt, 1e-10)),
        math.sqrt(max(float(g_sum[1].item()) / tot_cnt, 1e-10)),
        math.sqrt(max(float(g_sum[2].item()) / tot_cnt, 1e-10)),
    ]

    # ------------------------------------------------------------------
    # Step 3: Sweep PostAttnSwiGLUTTT candidates on cached (x_mid, h_mlp)
    # ------------------------------------------------------------------
    base_role_w = dict(
        w_tool_resp=0.70, w_user=0.45, w_think=0.25, w_reply=0.85, w_tool_call=1.00, w_sys=0.00
    )
    high_tool_w = dict(
        w_tool_resp=1.00, w_user=0.60, w_think=0.35, w_reply=0.90, w_tool_call=1.00, w_sys=0.00
    )
    static_cfg = {
        "name": "static",
        "enabled": False,
        "chunk": int(dyn_chunk),
        "eta_mlp": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "eta_ultra": 0.0,
        "mlp_g_scale": mlp_g_scale,
        **base_role_w,
    }

    if enable_ttt:
        cands = [
            static_cfg,
            dict(static_cfg, name="head_2ts_mid", enabled=True, eta_fast=0.34, eta_slow=0.12, dec_fast=0.085, dec_slow=0.006),
            dict(static_cfg, name="head_3ts_conj", enabled=True, eta_ultra=0.34, eta_fast=0.34, eta_slow=0.14, dec_ultra=0.28, dec_fast=0.065, dec_slow=0.005, gamma_conj=0.14),
            dict(static_cfg, name="head_3ts_tilt", enabled=True, eta_ultra=0.34, eta_fast=0.34, eta_slow=0.14, dec_ultra=0.28, dec_fast=0.065, dec_slow=0.005, gamma_conj=0.14, gamma_neg=0.72, r0_pow=0.90),
            dict(static_cfg, name="mlp_only_004", enabled=True, eta_mlp=0.004, lam_mlp=0.04),
            dict(static_cfg, name="mlp_only_010", enabled=True, eta_mlp=0.010, lam_mlp=0.04),
            dict(static_cfg, name="mlp_only_020", enabled=True, eta_mlp=0.020, lam_mlp=0.05),
            dict(static_cfg, name="joint_003_3ts", enabled=True, eta_mlp=0.003, lam_mlp=0.04, eta_ultra=0.30, eta_fast=0.32, eta_slow=0.13, dec_ultra=0.28, dec_fast=0.065, dec_slow=0.005, gamma_conj=0.14),
            dict(static_cfg, name="joint_007_3ts", enabled=True, eta_mlp=0.007, lam_mlp=0.04, eta_ultra=0.30, eta_fast=0.32, eta_slow=0.13, dec_ultra=0.28, dec_fast=0.065, dec_slow=0.005, gamma_conj=0.14),
            dict(static_cfg, name="joint_012_3ts_tilt", enabled=True, eta_mlp=0.012, lam_mlp=0.05, eta_ultra=0.32, eta_fast=0.34, eta_slow=0.14, dec_ultra=0.28, dec_fast=0.065, dec_slow=0.005, gamma_conj=0.14, gamma_neg=0.72, r0_pow=0.90, **high_tool_w),
            dict(static_cfg, name="joint_018_c256", enabled=True, chunk=256, eta_mlp=0.018, lam_mlp=0.05, eta_ultra=0.28, eta_fast=0.34, eta_slow=0.14, dec_ultra=0.40, dec_fast=0.10, dec_slow=0.008, gamma_conj=0.14, gamma_neg=0.72, r0_pow=0.90, **high_tool_w),
        ]
        if smoke_mode:
            cands = [cands[0], cands[2], cands[5], cands[8]]
    else:
        cands = [static_cfg]

    inv_ln2 = 1.0 / math.log(2.0)
    ttt_results = []
    best_ttt_cfg = static_cfg
    best_ttt_bpb = float("inf")
    static_bpb = float("inf")

    for cfg in cands:
        loc_bits = 0.0
        loc_bytes = 0.0
        for item in val_cache:
            w_np, rst_np, _ = TTT.compute_causal_ttt_roles_and_weights(
                item["ids_list"], role_tbl,
                w_tool_resp=cfg["w_tool_resp"], w_user=cfg["w_user"], w_think=cfg["w_think"],
                w_reply=cfg["w_reply"], w_tool_call=cfg["w_tool_call"], w_sys=cfg["w_sys"],
            )
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            logits_r, _ = TTT.post_attn_swiglu_head_ttt(
                item["x_mid"], item["h_mlp"], Wg0, Wu0, Wd0, gp0, gf0, Wh0,
                item["ids"], w_tgt, w_np, rst_np, head_fisher, cfg, eps=eps, bij_lut=bij_lut,
            )
            nll = _eval_nll_at_pos(logits_r, item["ids"], item["arg_pos"])
            loc_bits += nll * inv_ln2
            loc_bytes += float(item["arg_bytes"])
        st_t = torch.tensor([loc_bits, loc_bytes], dtype=torch.float64, device=device)
        if use_ddp:
            dist.all_reduce(st_t, op=dist.ReduceOp.SUM)
        bpb = float(st_t[0].item()) / max(1.0, float(st_t[1].item()))
        if cfg["name"] == "static":
            static_bpb = bpb
        ttt_results.append((cfg["name"], round(bpb, 5), round(bpb - static_bpb, 5)))
        if bpb < best_ttt_bpb - 1e-5:
            best_ttt_bpb = bpb
            best_ttt_cfg = cfg

    # Only keep TTT enabled if it genuinely beats static on unseen-repo holdout
    if (static_bpb - best_ttt_bpb) <= 1e-4:
        best_ttt_cfg = static_cfg
        best_ttt_bpb = static_bpb

    t_ttt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[post_ttt] val_docs={len(val_texts)} mlp_g_scale={[round(x, 5) for x in mlp_g_scale]} "
            f"winner={best_ttt_cfg['name']} static={static_bpb:.5f} best={best_ttt_bpb:.5f} "
            f"delta={best_ttt_bpb - static_bpb:+.5f} ({t_ttt:.2f}s)",
            flush=True,
        )
        print(f"[post_ttt] table={ttt_results}", flush=True)

    # ------------------------------------------------------------------
    # Step 4: Build compact post-TTT records for val & fit docs, free x_mid/h_mlp
    # ------------------------------------------------------------------
    ptr_mod = None
    ptr_info = {"enabled": False}
    if enable_pointer:
        val_records = []
        for item in val_cache:
            w_np, rst_np, sr_np = TTT.compute_causal_ttt_roles_and_weights(
                item["ids_list"], role_tbl,
                w_tool_resp=best_ttt_cfg["w_tool_resp"], w_user=best_ttt_cfg["w_user"],
                w_think=best_ttt_cfg["w_think"], w_reply=best_ttt_cfg["w_reply"],
                w_tool_call=best_ttt_cfg["w_tool_call"], w_sys=best_ttt_cfg["w_sys"],
            )
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            logits_r, h_post = TTT.post_attn_swiglu_head_ttt(
                item["x_mid"], item["h_mlp"], Wg0, Wu0, Wd0, gp0, gf0, Wh0,
                item["ids"], w_tgt, w_np, rst_np, head_fisher, best_ttt_cfg, eps=eps, bij_lut=bij_lut,
            )
            ap = item["arg_pos"]
            lm_arg = logits_r.index_select(0, ap).to(torch.bfloat16)
            val_records.append({
                "ids": item["ids"].cpu(),
                "h": h_post.to(torch.bfloat16).cpu(),
                "lm_arg": lm_arg.cpu(),
                "src_role": torch.from_numpy(sr_np),
                "arg_pos": ap.cpu(),
                "arg_bytes": item["arg_bytes"],
            })
        val_cache.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        fit_records = []
        for idx in range(rank, len(fit_texts), world):
            txt = fit_texts[idx]
            ids_full = ctok.encode(txt)
            if len(ids_full) < 4:
                continue
            T = min(len(ids_full), seq_len)
            ids_list = ids_full[:T]
            arg_pos_np, arg_bytes = _extract_arg_positions_and_bytes(txt, ctok, ids_list, seq_len)
            if len(arg_pos_np) == 0 or arg_bytes <= 0:
                continue
            ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
            w_np, rst_np, sr_np = TTT.compute_causal_ttt_roles_and_weights(
                ids_list, role_tbl,
                w_tool_resp=best_ttt_cfg["w_tool_resp"], w_user=best_ttt_cfg["w_user"],
                w_think=best_ttt_cfg["w_think"], w_reply=best_ttt_cfg["w_reply"],
                w_tool_call=best_ttt_cfg["w_tool_call"], w_sys=best_ttt_cfg["w_sys"],
            )
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                x_mid, h_mlp = _forward_pre_last_mlp(model, rope, ids_t, eos_id, eot_id)
                logits_r, h_post = TTT.post_attn_swiglu_head_ttt(
                    x_mid, h_mlp, Wg0, Wu0, Wd0, gp0, gf0, Wh0,
                    ids_t, w_tgt, w_np, rst_np, head_fisher, best_ttt_cfg, eps=eps, bij_lut=bij_lut,
                )
            ap = torch.from_numpy(arg_pos_np).to(device=device, dtype=torch.long)
            lm_arg = logits_r.index_select(0, ap).to(torch.bfloat16)
            fit_records.append({
                "ids": ids_t.cpu(),
                "h": h_post.to(torch.bfloat16).cpu(),
                "lm_arg": lm_arg.cpu(),
                "src_role": torch.from_numpy(sr_np),
                "arg_pos": ap.cpu(),
                "arg_bytes": int(arg_bytes),
            })
            del x_mid, h_mlp, logits_r, h_post

        p_canon, p_emit = MHP.build_pointer_tables(ctok, canon_np)
        ptr_mod = MHP.MHSessionPointer(D, p_canon, p_emit, n_heads=ptr_heads, head_dim=ptr_head_dim)
        steps_eff = 24 if smoke_mode else int(ptr_steps)
        ptr_mod, ptr_info = MHP.fit_mh_pointer_ddp(
            ptr_mod, fit_records, val_records,
            open_id=tc_open_id, close_id=tc_close_id, eot_id=eot_id, eos_id=eos_id,
            device=device, rank=rank, world=world, use_ddp=use_ddp,
            steps=steps_eff, q_batch=96, lr=3e-3, wd=1e-2, seed=seed,
        )
        ptr_info["n_heads"] = int(ptr_heads)
        ptr_info["head_dim"] = int(ptr_head_dim)
        if not ptr_info["enabled"]:
            ptr_mod = None
        if rank == 0:
            print(
                f"[post_ptr] fit_docs={len(fit_texts)} val_docs={len(val_texts)} "
                f"base(post_ttt)={ptr_info['val_base_bpb']:.5f} ptr={ptr_info['val_ptr_bpb']:.5f} "
                f"gain={ptr_info['val_gain_bpb']:+.5f} total_gain_vs_static={static_bpb - ptr_info['val_ptr_bpb']:+.5f} "
                f"enabled={ptr_info['enabled']} ({ptr_info['fit_s']:.2f}s)",
                flush=True,
            )
    else:
        val_cache.clear()

    # ------------------------------------------------------------------
    # Step 5: End-to-End Causality Verification (both TTT + Pointer active!)
    # ------------------------------------------------------------------
    causal_diff = 0.0
    if rank == 0:
        w_wrap = M._M(
            model, ctok, device, seq_len,
            dyn_cfg=best_ttt_cfg, head_fisher=head_fisher, pointer=ptr_mod,
        )
        c_sz = max(64, int(best_ttt_cfg.get("chunk", 128)))
        T_chk = min(seq_len, max(c_sz * 4 + 73, 640))
        g = torch.Generator().manual_seed(4242)
        x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
        # Inject real <tool_response>, <eos>, and <tool_call> tokens so BOTH TTT and Pointer fire!
        if tc_open_id >= 0 and T_chk > 200:
            x[0, T_chk // 3] = eos_id
            x[0, T_chk // 2 - 40] = tc_open_id
            if tc_close_id >= 0:
                x[0, T_chk - 10] = tc_close_id
        y = x.clone()
        cut = T_chk // 2 + 17
        y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
        lx = w_wrap.logits(x)[:, :cut]
        ly = w_wrap.logits(y)[:, :cut]
        causal_diff = float((lx - ly).abs().max().item())
        print(f"[post_check] end_to_end_causal_max_diff={causal_diff:.3e}", flush=True)
        if causal_diff > 1e-3:
            print("[post_check] WARNING: causal diff > 1e-3, disabling TTT+Pointer!", flush=True)
            best_ttt_cfg = static_cfg
            ptr_mod = None
            ptr_info["enabled"] = False

    if use_ddp:
        pkg = [best_ttt_cfg, ptr_info, causal_diff]
        dist.broadcast_object_list(pkg, src=0)
        best_ttt_cfg, ptr_info, causal_diff = pkg
        if not ptr_info.get("enabled", False):
            ptr_mod = None

    summary = {
        "static_bpb": round(static_bpb, 5),
        "best_ttt_name": best_ttt_cfg["name"],
        "best_ttt_bpb": round(best_ttt_bpb, 5),
        "ttt_delta_bpb": round(best_ttt_bpb - static_bpb, 5),
        "ttt_table": ttt_results,
        "mlp_g_scale": [round(x, 6) for x in mlp_g_scale],
        "pointer": ptr_info,
        "causal_max_diff": causal_diff,
        "total_post_s": round(time.perf_counter() - t0, 2),
    }
    return best_ttt_cfg, ptr_mod, ptr_info, summary
