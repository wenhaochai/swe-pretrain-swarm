"""Area A10 Wave-4 8xH100 Verification & Live `step 35,983` Stack (`gd_a2 + sac_full + A4`) Suite.

Verifies `sac_plus` and `sac_plus_keepres` directly against the live `1.2B` ladder stack
(`gd_a2 + host sac_full + A4`, `#aad67c1 #37/#38` & `#dbc99fe #25`) and `gd_a2 + sac_full`:
  1. CUDA `0.0`-ULP fwd/bwd unit parity, `torch.inference_mode()` safety, `0` live FP32 `residual`
     storages after forward under `sac_plus`, and 5-step `ShardedInklingMuonH` (`p._version == 0`
     `.data` copy) `0.0`-ULP + zero-reallocation weight-cache verification.
  2. `130M`, `300M`, `520M` (`checkpoint_loop=False`) untouched check (smoke) / 4-arm `BAAB` (`baab200`).
  3. `1.2B` (`18, 2048, 5696, 16/4, 128; 32, 1, split`) worst-case single-32K-doc + 100%-`cat=6` MTP
     calibration (`peak_alloc_gib`, `peak_reserved_gib <= 72.0 GiB`, `med_ms`, `step-1 |dL|`) on both
     `gd_a2` and live `gd_a2 + A4` (`scan_r32_u1_w1` deterministic Part B backward).
  4. Symmetric drift-cancelled real-stream `BAAB` on live `1.2B` `gd_a2 + A4` (`[keepres_0, plus_0,
     base_0, base_1, plus_1, keepres_1]` in smoke; 200-step 4-arm `[cand_0, base_0, base_1, cand_1]`
     with full per-step `[a10_w4:baab_step]` stdout table in `baab200`) + cross-mode checkpoint resume.
  5. Full cache/state reset before returning to clocked `130M` `train.py`.

Collective safety (`01:48 UTC` addendum): zero collectives inside `finally:` blocks; all rank-0-only
work wrapped in `try/except` with `traceback.print_exc()` and fallback `dist.broadcast_object_list`.
"""
from __future__ import annotations

import gc
import json
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

LADDER_SHAPES: dict[str, dict] = {
    "130m": dict(
        layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0, ks="gd_g1",
    ),
    "300m": dict(
        layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0, ks="gd_g1",
    ),
    "520m": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0, ks="gd_g1",
    ),
    "1_2b": dict(
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1, ks="gd_a2",
    ),
}


# ------------------------------------------------------------------------------
# Live `step 35,983` Area A4 (`ea0ce6adb`, `#dbc99fe #25`) Baseline Harness Wiring
# ------------------------------------------------------------------------------
def _make_a4_pre_fns(M, inkling_sconv, sr35_static_sconv_kv):
    def _slide_pre_a4(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        wq: torch.Tensor,
        q_scale: torch.Tensor,
        wk: torch.Tensor,
        k_sconv_w: torch.Tensor,
        wv: torch.Tensor,
        v_sconv_w: torch.Tensor,
        wsink: torch.Tensor,
        wrel: torch.Tensor,
        rel_scale: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        H: int,
        KV: int,
        hd: int,
        d_rel: int,
        qk_clip: float,
        rel_clip: float,
        eps: float,
    ):
        N = q_in.shape[0]
        dt = q_in.dtype
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        q = M.scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        k_raw = F.linear(k_in, wk.to(dt))
        v_raw = F.linear(v_in, wv.to(dt))
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        rel_states = M.scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        k_conv_2d, v_conv_2d = sr35_static_sconv_kv.static_sconv_kv(
            k_raw, v_raw, k_sconv_w, v_sconv_w, same1, same2, same3
        )
        k = M.l2_clip(k_conv_2d.view(N, KV, hd), qk_clip)
        v = M.unweighted_rms_norm_f32(v_conv_2d.view(N, KV, hd), eps).to(dt)
        return q, k, v, rel_states, sinks

    def _full_pre_a4(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        wq: torch.Tensor,
        q_scale: torch.Tensor,
        wk: torch.Tensor,
        k_static_w: torch.Tensor,
        k_wproj: torch.Tensor,
        wv: torch.Tensor,
        v_static_w: torch.Tensor,
        v_wproj: torch.Tensor,
        wsink: torch.Tensor,
        wrel: torch.Tensor,
        rel_scale: torch.Tensor,
        log_scale: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        H: int,
        KV: int,
        hd: int,
        d_rel: int,
        qk_clip: float,
        rel_clip: float,
        eps: float,
    ):
        N = q_in.shape[0]
        dt = q_in.dtype
        ls = log_scale[:, None, None]
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        q = (M.scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
        k_conv, v_conv = inkling_sconv.dynamic_sconv_kv_proj(
            k_in, wk, k_static_w, k_wproj,
            v_in, wv, v_static_w, v_wproj,
            same1, same2, same3, KV,
        )
        k = M.l2_clip(k_conv.view(N, KV, hd), qk_clip)
        v = M.unweighted_rms_norm_f32(v_conv.view(N, KV, hd), eps).to(dt)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        rel_states = (M.scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
        return q, k, v, rel_states, sinks

    return _slide_pre_a4, _full_pre_a4


def reset_and_configure_stack(
    *,
    device: torch.device,
    rank: int,
    world: int,
    M,
    OZ,
    inkling_ckpt,
    inkling_sconv,
    inkling_static_sconv,
    inkling_attn_fused,
    sr43_sac_ckpt,
    sr35_static_sconv_kv,
    shape_key: str,
    attn_ks: str,
    enable_a4: bool,
    hidden: int,
    kv_heads: int,
    head_dim: int,
    N_micro: int,
    compile_on: bool,
) -> None:
    """Reset Dynamo/Inductor/Triton/attention/SAC caches and configure exact baseline stack."""
    try:
        torch._dynamo.reset()
    except Exception:
        pass

    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    if hasattr(M, "_msg_gate_fn"):
        M._MSG_GATE = M._msg_gate_fn
    M.G2_EPILOGUE = False
    M.G2_KERNEL = False
    M.G2_BWD2 = 0

    OZ._muon_shard_c_row = OZ._muon_shard_step_row
    OZ._muon_shard_c_col = OZ._muon_shard_step_col
    OZ._muon_shard_c_row_wd = OZ._muon_shard_step_row_wd
    OZ._muon_shard_c_col_wd = OZ._muon_shard_step_col_wd
    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
    OZ._adamh_sh2_wd_c = OZ._adamh_sharded_part2_wd

    sr43_sac_ckpt.reset_sac_compiled_helpers()
    sr43_sac_ckpt.clear_weight_cache()

    for cname in ("_BOUNDS_CACHE", "_BOUNDS_OWNER", "_GL_STATE"):
        cobj = getattr(inkling_attn_fused, cname, None)
        if isinstance(cobj, dict):
            cobj.clear()
    gl_rep = getattr(inkling_attn_fused, "_GL_REPORT", None)
    if isinstance(gl_rep, list):
        gl_rep.clear()

    if hasattr(inkling_sconv, "set_mode"):
        inkling_sconv.set_mode(0)
    if hasattr(inkling_sconv, "FWD_IMPL"):
        inkling_sconv.FWD_IMPL.clear()
    if hasattr(inkling_sconv, "BWD_IMPL"):
        inkling_sconv.BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "BWD_IMPL"):
        inkling_static_sconv.BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
        inkling_static_sconv.RES3_BWD_IMPL.clear()
    if sr35_static_sconv_kv is not None:
        if hasattr(sr35_static_sconv_kv, "FWD_KV_IMPL"):
            sr35_static_sconv_kv.FWD_KV_IMPL.clear()
        if hasattr(sr35_static_sconv_kv, "BWD_KV_IMPL"):
            sr35_static_sconv_kv.BWD_KV_IMPL.clear()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_ks = "v2_base" if attn_ks == "v2_base" else "gd_joint_opt"
    M.configure_kernel_set(base_ks, size=shape_key)
    inkling_attn_fused.set_kernel_set(attn_ks)
    M._InklingTritonAttn = inkling_attn_fused.ACTIVE_ATTN_CLS
    M.ACTIVE_KERNEL_SET = attn_ks
    inkling_ckpt.set_kernel_set(attn_ks)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (attn_ks != "v2_base")

    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)

    kv_dim = int(kv_heads) * int(head_dim)
    if device.type == "cuda" and attn_ks != "v2_base":
        obj = [{}, {}, {}, {}]
        if rank == 0:
            try:
                cs_list = sorted({int(hidden), kv_dim})
                if hasattr(inkling_static_sconv, "select_bwd_impl"):
                    b_ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=int(N_micro), iters=15)
                    obj[0] = b_ch
                if enable_a4:
                    if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
                        r_ch, _ = inkling_static_sconv.select_res3_bwd_impl(device, [int(hidden)], N=int(N_micro), iters=15)
                        obj[1] = r_ch
                    if sr35_static_sconv_kv is not None and hasattr(sr35_static_sconv_kv, "select_kv_impl"):
                        fk_ch, bk_ch, _ = sr35_static_sconv_kv.select_kv_impl(device, [kv_dim], N=int(N_micro), iters=15)
                        obj[2] = fk_ch
                        obj[3] = bk_ch
            except Exception:
                traceback.print_exc()
                obj = [{}, {}, {}, {}]
        if world > 1 and dist.is_initialized():
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        if enable_a4:
            if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
                inkling_static_sconv.RES3_BWD_IMPL.update(obj[1])
            if sr35_static_sconv_kv is not None:
                if hasattr(sr35_static_sconv_kv, "FWD_KV_IMPL"):
                    sr35_static_sconv_kv.FWD_KV_IMPL.update(obj[2])
                if hasattr(sr35_static_sconv_kv, "BWD_KV_IMPL"):
                    sr35_static_sconv_kv.BWD_KV_IMPL.update(obj[3])

    slide_a4_fn = None
    full_a4_fn = None
    if enable_a4 and sr35_static_sconv_kv is not None:
        if hasattr(inkling_sconv, "set_mode"):
            inkling_sconv.set_mode(1)
        # Pin deterministic Part B backward (`scan_r32_u1_w1`, `ATOMIC_DSW=0`) per `#dbc99fe #25` Note 4 & `#aad67c1 #38`
        inkling_sconv.BWD_IMPL[("kv", int(N_micro), int(kv_heads), int(head_dim))] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[("kv", int(kv_heads), int(head_dim))] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[(int(N_micro), int(kv_heads), int(head_dim))] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[(int(kv_heads), int(head_dim))] = "scan_r32_u1_w1"

        M.static_sconv_scale = inkling_static_sconv.static_sconv_scale
        M.static_sconv_res = inkling_static_sconv.static_sconv_res
        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BWD2 = 3
        slide_a4_fn, full_a4_fn = _make_a4_pre_fns(M, inkling_sconv, sr35_static_sconv_kv)
        M._SLIDE_PRE = slide_a4_fn
        M._FULL_PRE = full_a4_fn

    if compile_on and device.type == "cuda":
        M.compile_blocks()
        if enable_a4 and slide_a4_fn is not None and full_a4_fn is not None:
            M._SLIDE_PRE = torch.compile(slide_a4_fn, dynamic=False)
            M._FULL_PRE = torch.compile(full_a4_fn, dynamic=False)
        OZ.compile_optim_helpers()
        sr43_sac_ckpt.compile_sac_helpers()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


# ------------------------------------------------------------------------------
# Stage 1: Rank-0 CUDA `0.0`-ULP Unit + 5-Step `ShardedInklingMuonH` + `A4` Storage Suite
# ------------------------------------------------------------------------------
def run_stage1_unit_checks(
    *,
    device: torch.device,
    rank: int,
    world: int,
    M,
    OZ,
    inkling_ckpt,
    inkling_static_sconv,
    sr43_sac_ckpt,
) -> dict:
    obj = [True, "", {}]
    if rank == 0:
        try:
            t0 = time.perf_counter()
            unit_res: dict = {}

            for hd_t, d_t, inter_t, h_t, kv_t in ((64, 512, 576, 8, 2), (128, 512, 640, 4, 2)):
                cfg = dict(
                    M.CONFIG,
                    vocab=1024, bos_id=1, eos_id=2, eot_id=3,
                    layers=6, hidden=d_t, inter=inter_t, heads=h_t, kv_heads=kv_t, head_dim=hd_t,
                    qk_l2_clip_threshold=16.0, seq_len=512, sliding_window_size=128, d_rel=16, rel_extent=128,
                    sconv_kernel_size=4, loop_start=3, loop_end=6, loop_num_passes=1,
                    n_layers_per_attn_res_block=3, checkpoint_loop=True,
                    full_attn_every=6, full_attn_offset=3,
                    use_split_band=True, use_smear=True, indep_head=True,
                    sublayer_scale=True, attn_out_scale_init=2.0, mlp_out_scale_init=0.5, emb_drop=0.0,
                )
                for a4_flag in (False, True):
                    M.G2_EPILOGUE = bool(a4_flag)
                    M.G2_KERNEL = bool(a4_flag)
                    M.G2_BWD2 = 3 if a4_flag else 0
                    if a4_flag and hasattr(inkling_static_sconv, "static_sconv_res"):
                        M.static_sconv_scale = inkling_static_sconv.static_sconv_scale
                        M.static_sconv_res = inkling_static_sconv.static_sconv_res
                    elif a4_flag:
                        continue

                    torch.manual_seed(9100 + hd_t + int(a4_flag))
                    ids_2d = torch.randint(4, 1000, (2, 256), device=device)
                    ids_2d[0, 120] = 2
                    ids_2d[1, 180] = 2
                    cu, mx = M.doc_boundaries(ids_2d, eos_id=2)
                    ids_1d = ids_2d.reshape(-1)
                    dy = torch.randn((512, d_t), device=device, dtype=torch.bfloat16)

                    ref_out = None
                    ref_grads = None
                    live_res_counts: dict[str, int] = {}

                    for mode_m in ("sac_full", "sac_plus_keepres", "sac_plus"):
                        inkling_ckpt.set_mode(mode_m)
                        sr43_sac_ckpt.clear_weight_cache()
                        mod = M.Inkling2Mini(cfg).to(device)
                        mod.init_weights(77)
                        mod.train()

                        res_ptrs: list[int] = []
                        orig_core = sr43_sac_ckpt._sac_mlp_norm_core

                        def _spy_core(M_arg, blk_arg, mlp_b, res_t, msg_arg, dt_arg, f_arg, _orig=orig_core, _lst=res_ptrs):
                            _lst.append(res_t.untyped_storage().data_ptr())
                            return _orig(M_arg, blk_arg, mlp_b, res_t, msg_arg, dt_arg, f_arg)

                        sr43_sac_ckpt._sac_mlp_norm_core = _spy_core
                        out = mod.hidden(ids_1d, cu, mx)
                        sr43_sac_ckpt._sac_mlp_norm_core = orig_core

                        gc.collect()
                        live_ptrs = {
                            o.untyped_storage().data_ptr()
                            for o in gc.get_objects()
                            if type(o) is torch.Tensor and o.is_cuda and o.numel() > 0
                        }
                        live_res_counts[mode_m] = sum(1 for p in res_ptrs if p in live_ptrs)

                        (out * dy).sum().backward()
                        g_map = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}

                        if mode_m == "sac_full":
                            ref_out = out.detach().clone()
                            ref_grads = g_map
                            with torch.inference_mode():
                                out_inf = mod.hidden(ids_1d, cu, mx)
                            with torch.no_grad():
                                out_ng = mod.hidden(ids_1d, cu, mx)
                            inf_diff = float((out_inf.float() - out_ng.float()).abs().max().item())
                            if inf_diff != 0.0:
                                raise AssertionError(f"inference_mode vs no_grad diff={inf_diff}")
                        else:
                            od = float((out.float() - ref_out.float()).abs().max().item())
                            gd = max(float((g_map[k] - ref_grads[k]).abs().max().item()) for k in ref_grads)
                            if od != 0.0 or gd > 0.0:
                                raise AssertionError(f"hd={hd_t} a4={a4_flag} {mode_m}: out_diff={od} grad_diff={gd}")

                        del mod, out, g_map
                        sr43_sac_ckpt.clear_weight_cache()

                    if live_res_counts.get("sac_plus", -1) != 0 or live_res_counts.get("sac_full", 0) != 6:
                        raise AssertionError(f"Unexpected live residual counts (hd={hd_t}, a4={a4_flag}): {live_res_counts}")
                    unit_res[f"hd{hd_t}_a4{int(a4_flag)}"] = {"max_ulp": 0.0, "live_res": live_res_counts}

            # 5-step single-rank `ShardedInklingMuonH` (`world=1`, `p._version == 0` `.data` copy) `0.0`-ULP check
            M.G2_EPILOGUE = False
            M.G2_KERNEL = False
            cfg_m = dict(
                M.CONFIG,
                vocab=1024, bos_id=1, eos_id=2, eot_id=3,
                layers=6, hidden=256, inter=320, heads=4, kv_heads=2, head_dim=64,
                qk_l2_clip_threshold=16.0, seq_len=256, sliding_window_size=64, d_rel=16, rel_extent=64,
                sconv_kernel_size=4, loop_start=3, loop_end=6, loop_num_passes=1,
                n_layers_per_attn_res_block=3, checkpoint_loop=True,
                full_attn_every=6, full_attn_offset=3,
                use_split_band=True, use_smear=True, indep_head=True,
                sublayer_scale=True, attn_out_scale_init=2.0, mlp_out_scale_init=0.5, emb_drop=0.0,
            )
            step_batches = []
            torch.manual_seed(5511)
            for _ in range(5):
                mb0 = torch.randint(4, 1000, (1, 256), device=device)
                mb1 = torch.randint(4, 1000, (1, 256), device=device)
                dy0 = torch.randn((256, 256), device=device, dtype=torch.bfloat16)
                dy1 = torch.randn((256, 256), device=device, dtype=torch.bfloat16)
                step_batches.append((mb0, mb1, dy0, dy1))

            hist_by_mode: dict[str, tuple[list[float], dict[str, torch.Tensor]]] = {}
            for mode_m in ("sac_full", "sac_plus"):
                inkling_ckpt.set_mode(mode_m)
                sr43_sac_ckpt.clear_weight_cache()
                mod = M.Inkling2Mini(cfg_m).to(device)
                mod.init_weights(99)
                opt = OZ.ShardedInklingMuonH(
                    mod, rank=0, world=1, horizon_b2=True, mom_warm_steps=4,
                    emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
                )
                l_hist = []
                ptrs_s0 = None
                ptrs_s4 = None
                for st_i, (mb0, mb1, dy0, dy1) in enumerate(step_batches):
                    opt.zero_grads()
                    l_acc = 0.0
                    for mb, dyi in ((mb0, dy0), (mb1, dy1)):
                        cu_i, mx_i = M.doc_boundaries(mb, eos_id=2)
                        h_i = mod.hidden(mb.reshape(-1), cu_i, mx_i)
                        ls = (h_i.float() * dyi.float()).mean()
                        ls.backward()
                        l_acc += float(ls.detach().item())
                    if mode_m == "sac_plus":
                        snap = {k: v[5].data_ptr() for k, v in sr43_sac_ckpt._W_CACHE.items()}
                        if st_i == 0:
                            ptrs_s0 = snap
                        elif st_i == 4:
                            ptrs_s4 = snap
                    opt.step(0.015, 0.006, opt.g_head_sh, [], mom_cd_frac=1.0, batch_mult=1.0, fball_radius_scale=1.0)
                    l_hist.append(l_acc)
                if mode_m == "sac_plus":
                    mu_vers = {p._version for p in opt.muon_params}
                    if ptrs_s0 != ptrs_s4 or len(ptrs_s0 or {}) != 62 or mu_vers != {0}:
                        raise AssertionError(
                            f"Muon cache check failed: len={len(ptrs_s0 or {})}, same_ptr={ptrs_s0 == ptrs_s4}, vers={mu_vers}"
                        )
                p_map = {n: p.detach().clone() for n, p in mod.named_parameters()}
                hist_by_mode[mode_m] = (l_hist, p_map)
                del mod, opt
                sr43_sac_ckpt.clear_weight_cache()

            l_diff_5 = max(abs(a - b) for a, b in zip(hist_by_mode["sac_full"][0], hist_by_mode["sac_plus"][0]))
            p_diff_5 = max(
                float((hist_by_mode["sac_full"][1][k] - hist_by_mode["sac_plus"][1][k]).abs().max().item())
                for k in hist_by_mode["sac_full"][1]
            )
            if l_diff_5 != 0.0 or p_diff_5 != 0.0:
                raise AssertionError(f"5-step ShardedInklingMuonH mismatch: l_diff={l_diff_5}, p_diff={p_diff_5}")
            unit_res["muon_5step_ver0"] = {
                "cached_weights": 62,
                "zero_realloc": True,
                "loss_diff": l_diff_5,
                "param_diff": p_diff_5,
                "sec": round(time.perf_counter() - t0, 2),
            }
            obj = [True, "", unit_res]
        except Exception as exc:
            traceback.print_exc()
            obj = [False, f"{type(exc).__name__}: {exc}", {}]

    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(obj, src=0)
    if not obj[0]:
        raise RuntimeError(f"[a10_w4:stage1] FAILED: {obj[1]}")
    if rank == 0:
        print("[a10_w4:stage1_unit]", json.dumps(obj[2]), flush=True)
    return obj[2]


# ------------------------------------------------------------------------------
# Generic Collective-Safe Multi-Step DDP Runner (for All 4 Ladder Shapes)
# ------------------------------------------------------------------------------
def _build_shape_mcfg(M, ctok, spec: dict, T: int) -> dict:
    eos_id = int(ctok.eos_id)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    L_s = int(spec["layers"])
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=eos_id,
        eot_id=eot_id,
        layers=L_s,
        hidden=int(spec["hidden"]),
        inter=int(spec["inter"]),
        heads=int(spec["heads"]),
        kv_heads=int(spec["kv_heads"]),
        head_dim=int(spec["head_dim"]),
        qk_l2_clip_threshold=float(spec["qk_l2_clip"]),
        seq_len=T,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=min(3, max(0, L_s - 1)),
        loop_end=L_s,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(spec["act_ckpt"]),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


def _run_ddp_arm(
    *,
    arm_label: str,
    ckpt_mode: str,
    unpatch_ckpt: bool = False,
    n_steps: int,
    warmup_steps: int,
    worst_case_batch: bool = False,
    save_ckpt_at_step: int = 0,
    resume_from_ckpt: dict | None = None,
    start_step_1idx: int = 1,
    shape_key: str,
    spec: dict,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    lr_mult: float,
    ce_chunk_arg: int,
    mtp_cap_arg: int,
    compile_on: bool,
    ctok,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    stream,
    T: int,
    M,
    OZ,
    CK,
    LEX,
    inkling_ckpt,
    sr43_sac_ckpt,
    InklingLoaderCls,
    ToolCallMTPAdapterCls,
    step_wsd_schedule_fn,
    compute_aux_schedules_fn,
    t_proc0: float,
) -> dict:
    eos_id = int(ctok.eos_id)
    D_s = int(spec["hidden"])
    B_s = max(world, int(spec["batch"]))
    if B_s % world != 0:
        B_s = ((B_s + world - 1) // world) * world
    bl_s = B_s // world
    micro_s = min(bl_s, max(1, int(spec["micro"])))
    while bl_s % micro_s != 0 and micro_s > 1:
        micro_s -= 1
    n_micro_s = bl_s // micro_s
    N_micro_s = micro_s * T

    orig_grad_ckpt = M.grad_ckpt
    if unpatch_ckpt:
        from torch.utils.checkpoint import checkpoint as _t_ckpt
        M.grad_ckpt = _t_ckpt
    else:
        inkling_ckpt.patch(M)
        inkling_ckpt.set_mode(ckpt_mode)
    inkling_ckpt.reset_stats()
    sr43_sac_ckpt.clear_weight_cache()

    mcfg_s = _build_shape_mcfg(M, ctok, spec, T)
    total_steps_s = max(1, stream.n // B_s)
    batch_mult_s = float(B_s) / 16.0
    sde_mult_s = (batch_mult_s ** 0.35) if batch_mult_s > 1.001 else 1.0
    base_scale_s = ((512.0 / float(D_s)) ** 0.5) * float(lr_mult) * sde_mult_s
    peak_lr_s = 0.02 * base_scale_s
    peak_adam_lr_s = 0.008 * base_scale_s
    peak_mtp_lr_s = 0.003 * base_scale_s
    wup_s = min(200, max(1, total_steps_s // 100))
    anneal_min = 0.15
    mtp_cap_micro_s = max(16, min(int(mtp_cap_arg) // n_micro_s, N_micro_s))
    ce_chunk_s = min(int(ce_chunk_arg), N_micro_s)

    CK.verify_dense_bf16_ce(ctok.vocab_size, D_s, device)

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    model_s = M.Inkling2Mini(mcfg_s).to(device)
    model_s.init_weights(seed)
    model_s.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model_s.embed.weight.data, surf_rows_all)
    model_s.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model_s.lm_head.weight.data, surf_rows_all)

    opt_s = OZ.ShardedInklingMuonH(
        model_s,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=min(200, max(2, total_steps_s // 20)),
        emb_wd=0.04,
        muon_wd=0.0,
        head_wd=0.0,
        head_row_eq=0.15,
    )
    if compile_on and device.type == "cuda":
        opt_s.warmup_compiled_helpers()

    mtp_s = ToolCallMTPAdapterCls(D_s, eps=mcfg_s["eps"]).to(device)
    mtp_s.init_weights(seed)
    mtp_params_s = list(mtp_s.parameters())
    mtp_flat_s = torch.zeros(sum(p.numel() for p in mtp_params_s), dtype=torch.float32, device=device)
    mtp_views_s = []
    off_x = 0
    for p in mtp_params_s:
        nm = p.numel()
        fv = mtp_flat_s[off_x : off_x + nm].view_as(p)
        mtp_views_s.append(fv)
        p.grad = fv
        off_x += nm
    mtp_opt_s = torch.optim.AdamW(
        mtp_params_s, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
    )

    if resume_from_ckpt is not None:
        model_s.load_state_dict({k: v.to(device) for k, v in resume_from_ckpt["model"].items()})
        mtp_s.load_state_dict({k: v.to(device) for k, v in resume_from_ckpt["mtp"].items()})
        opt_s.load_rank_state_dict(resume_from_ckpt["opt_rank"])
        mtp_opt_s.load_state_dict(resume_from_ckpt["mtp_opt"])

    mtp_ws_s = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro_s, vocab=ctok.vocab_size, hidden=D_s, device=device, world=1, alloc_wgrad=False
    )
    mtp_zmask_s = torch.zeros(mtp_cap_micro_s, dtype=torch.float32, device=device)
    ce_ws_s = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_s, vocab=ctok.vocab_size, hidden=D_s, device=device, world=world, surf_rows=surf_rows_all
    )
    gW_acc_s = torch.zeros_like(ce_ws_s.gW_fp32_pad) if (n_micro_s > 1 or bl_s > 1) else None
    args_stats_s = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    hworks_s: list = []

    ldr_s = None
    synth_batches = None
    if worst_case_batch:
        g_syn = torch.Generator(device="cpu")
        g_syn.manual_seed(77000 + seed * 100 + rank)
        synth_batches = []
        for _ in range(n_steps):
            ids_syn = torch.randint(4, min(ctok.vocab_size, 32000), (bl_s, T), generator=g_syn, dtype=torch.int64)
            ids_syn[ids_syn == eos_id] = 4
            cats_syn = torch.full((bl_s, T), 6, dtype=torch.uint8)
            synth_batches.append((ids_syn, cats_syn))
    else:
        ldr_s = InklingLoaderCls(
            stream, B_s, rank, world, 42 + seed, start_step=max(0, start_step_1idx - 1), pin=(device.type == "cuda")
        )

    rng_base = 133700 + seed * 100 + rank + (start_step_1idx - 1) * 9973
    torch.manual_seed(rng_base)
    np.random.seed(rng_base % (2 ** 31 - 1))
    if device.type == "cuda":
        torch.cuda.manual_seed(rng_base)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if resume_from_ckpt is not None and "rng_cpu" in resume_from_ckpt:
        torch.set_rng_state(resume_from_ckpt["rng_cpu"])
        np.random.set_state(resume_from_ckpt["rng_np"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(resume_from_ckpt["rng_cuda"], device=device)

    model_s.train()
    losses_gpu_s: list[torch.Tensor] = []
    ms_hist_s: list[float] = []
    saved_ckpt_out: dict | None = None

    for local_i in range(n_steps):
        st_i = start_step_1idx + local_i
        if worst_case_batch:
            ids_cpu, cats_cpu = synth_batches[local_i]
            ids_bl = ids_cpu.to(device=device, non_blocking=True)
            cats_bl = cats_cpu.to(device=device, non_blocking=True)
        else:
            ids_bl, cats_bl = ldr_s.next(device)

        if local_i == 1 and device.type == "cuda":
            # Measure steady-state step-2+ peak HBM (with full optimizer state + BF16 weight cache materialized)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_a0 = time.perf_counter()

        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule_fn(
            step_1idx=st_i, total_steps=total_steps_s, peak_lr=peak_lr_s, warmup_steps=wup_s, anneal_min=anneal_min
        )
        adam_lr_cur = peak_adam_lr_s * (lr_cur / max(1e-12, peak_lr_s))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules_fn(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        )
        mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)

        micro_in_s = []
        w_tot_s = torch.zeros((), dtype=torch.float32, device=device)
        w2_tot_s = torch.zeros((), dtype=torch.float32, device=device)
        w3_tot_s = torch.zeros((), dtype=torch.float32, device=device)
        for m_i in range(n_micro_s):
            ids_2d = ids_bl[m_i * micro_s : (m_i + 1) * micro_s]
            cats_2d = cats_bl[m_i * micro_s : (m_i + 1) * micro_s]
            cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
            tgt_2d = torch.roll(ids_2d, -1, dims=1)
            cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
            boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
            boundary[:, -1] = True
            valid = (~boundary).reshape(-1)
            vf = valid.to(torch.float32)
            ids_1d = ids_2d.reshape(-1)
            tgt_1d = tgt_2d.reshape(-1)
            cat_idx = cat_tgt_2d.reshape(-1).long()
            w_m = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
            w_tot_s = w_tot_s + w_m.sum()
            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_m = torch.where(use_conj, raw_phi, -1)
            else:
                conj_m = None
            idx2 = idx3 = w2_sel = w3_sel = None
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap_micro_s, N_loc - 1)
                    jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                    _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_tot_s = w2_tot_s + w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap_micro_s, N_loc - 2)
                    jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                    _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
                    w3_tot_s = w3_tot_s + w3_sel.sum()
            micro_in_s.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

        w_stats = torch.stack([w_tot_s, w2_tot_s, w3_tot_s])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

        opt_s.zero_grads()
        mtp_flat_s.zero_()
        for fv, p in zip(mtp_views_s, mtp_params_s):
            if p.grad is not fv:
                p.grad = fv
        hworks_s.clear()
        if gW_acc_s is not None and n_micro_s > 1:
            gW_acc_s.zero_()

        loss_step = torch.zeros((), dtype=torch.float32, device=device)
        W_det = opt_s.head_act.detach() if mtp_active else None
        emb_det = None
        if mtp_active:
            emb_det = model_s.embed.weight.detach()
            if model_s.surface_rows is not None and model_s.surface_rows.numel() > 0:
                emb_det = LEX.compose_vocab(emb_det, model_s.surface_rows)

        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_in_s):
            is_last = (m_i == n_micro_s - 1)
            h = model_s.hidden(ids_1d, cu, mx)
            if head_drop_cur > 0.0 and model_s.training:
                h = F.dropout(h, p=head_drop_cur, training=True)
            if n_micro_s == 1:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], w_work, 1.0, ce_ws_s, opt_s.g_head_sh, hworks_s, args_stats_s,
                    conj_m, beta_conj_cur, True, 0.0,
                )
            else:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws_s, None, None, args_stats_s,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                gW_acc_s.add_(ce_ws_s.gW_fp32_pad)
                if is_last:
                    if world > 1 and dist.get_backend() != "gloo":
                        hworks_s.append(
                            dist.reduce_scatter_tensor(opt_s.g_head_sh, gW_acc_s, op=dist.ReduceOp.AVG, async_op=True)
                        )
                    elif world > 1:
                        hworks_s.append(dist.all_reduce(gW_acc_s, op=dist.ReduceOp.AVG, async_op=True))
                    else:
                        opt_s.g_head_sh.copy_(gW_acc_s[: opt_s.g_head_sh.shape[0]])
            loss_step = loss_step + loss_m.detach()
            tot_m = loss_m
            if mtp_active:
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    z2 = mtp_s.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt_1d.index_select(0, idx2)))
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt_1d.index_select(0, idx2 + 1), w2_sel, mtp_zmask_s[:m2],
                        w_stats[1], None, 8.0, mtp_ws_s, None, None, None, None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    z3 = mtp_s.head3(
                        h.index_select(0, idx3),
                        emb_det.index_select(0, tgt_1d.index_select(0, idx3)),
                        emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
                    )
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt_1d.index_select(0, idx3 + 2), w3_sel, mtp_zmask_s[:m3],
                        w_stats[2], None, 8.0, mtp_ws_s, None, None, None, None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam3_cur * loss3
            tot_m.backward()

        mtp_work = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_views_s, mtp_params_s):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_s, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_gloo = gW_acc_s if (n_micro_s > 1) else ce_ws_s.gW_fp32_pad
        opt_s.step(
            lr_cur, adam_lr_cur, gW_src_gloo, hworks_s,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult_s, fball_radius_scale=1.0,
        )
        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_norm = mtp_flat_s.norm()
                mtp_flat_s.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                for grp in mtp_opt_s.param_groups:
                    grp["lr"] = mtp_lr
                mtp_opt_s.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_hist_s.append((time.perf_counter() - t_a0) * 1000.0)
        losses_gpu_s.append(loss_step.detach())

        if save_ckpt_at_step > 0 and st_i == save_ckpt_at_step:
            opt_s.sync_fp32_to_model()
            saved_ckpt_out = {
                "model": {k: v.detach().cpu().clone() for k, v in model_s.state_dict().items()},
                "mtp": {k: v.detach().cpu().clone() for k, v in mtp_s.state_dict().items()},
                "opt_rank": opt_s.rank_state_dict(),
                "mtp_opt": {
                    "state": {
                        k: {sk2: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv) for sk2, sv in v.items()}
                        for k, v in mtp_opt_s.state_dict()["state"].items()
                    },
                    "param_groups": mtp_opt_s.state_dict()["param_groups"],
                },
                "rng_cpu": torch.get_rng_state(),
                "rng_np": np.random.get_state(),
                "rng_cuda": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None,
            }

    if ldr_s is not None:
        ldr_s.stop()

    loss_vec = torch.stack(losses_gpu_s).to(dtype=torch.float64)
    if world > 1:
        dist.all_reduce(loss_vec, op=dist.ReduceOp.SUM)
        loss_vec.div_(float(world))

    ms_vec = torch.tensor(ms_hist_s, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(ms_vec, op=dist.ReduceOp.MAX)
    ms_max_list = [float(x) for x in ms_vec.cpu().tolist()]
    steady = ms_max_list[warmup_steps:] if len(ms_max_list) > warmup_steps else ms_max_list
    med_ms = float(np.median(steady)) if steady else 0.0

    pk_alloc = (float(torch.cuda.max_memory_allocated(device)) / float(2 ** 30)) if device.type == "cuda" else 0.0
    pk_resv = (float(torch.cuda.max_memory_reserved(device)) / float(2 ** 30)) if device.type == "cuda" else 0.0
    mem_v = torch.tensor([pk_alloc, pk_resv], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_v, op=dist.ReduceOp.MAX)

    visits = dict(inkling_ckpt.STATS)
    if unpatch_ckpt:
        M.grad_ckpt = orig_grad_ckpt

    sr43_sac_ckpt.clear_weight_cache()
    del model_s, opt_s, mtp_s, mtp_opt_s, mtp_ws_s, ce_ws_s, gW_acc_s, mtp_flat_s
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "shape": shape_key,
        "arm": arm_label,
        "mode": "unpatched" if unpatch_ckpt else ckpt_mode,
        "med_ms": round(med_ms, 2),
        "peak_alloc_gib": round(float(mem_v[0].item()), 2),
        "peak_reserved_gib": round(float(mem_v[1].item()), 2),
        "step1_loss": float(loss_vec[0].item()),
        "last_loss": float(loss_vec[-1].item()),
        "losses": loss_vec.cpu(),
        "ms_steps": ms_max_list,
        "visits": visits,
        "ckpt": saved_ckpt_out,
        "wall_s": round(time.perf_counter() - t_proc0, 2),
    }
    if rank == 0:
        log_d = {k: v for k, v in res.items() if k not in ("losses", "ms_steps", "ckpt")}
        print("[a10_w4:arm]", json.dumps(log_d), flush=True)
    return res


def _summarize_pair(name: str, la: torch.Tensor, lb: torch.Tensor) -> dict:
    d = (la - lb).abs()
    tail = d[-10:] if d.numel() >= 10 else d
    return {
        "pair": name,
        "step1_dL": float(d[0].item()),
        "max_dL": float(d.max().item()),
        "rms_dL": float(torch.sqrt((d * d).mean()).item()),
        "last_dL": float(d[-1].item()),
        "tail10_mean_dL": float(tail.mean().item()),
    }


# ------------------------------------------------------------------------------
# Top-Level Entrypoint Invoked from `train.py` Before `130M` Model Init & `clock.init()`
# ------------------------------------------------------------------------------
def run_verify(
    *,
    run_mode: str,
    cand_mode_200: str = "sac_plus",
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    lr_mult: float,
    ce_chunk_arg: int,
    mtp_cap_arg: int,
    compile_on: bool,
    ctok,
    canon_lut,
    phi_arr,
    stream,
    T: int,
    M,
    OZ,
    CK,
    LEX,
    inkling_ckpt,
    inkling_sconv,
    inkling_static_sconv,
    InklingLoaderCls,
    ToolCallMTPAdapterCls,
    step_wsd_schedule_fn,
    compute_aux_schedules_fn,
    t_proc0: float,
) -> dict:
    if device.type != "cuda":
        return {"skipped": "cpu"}

    import inkling_attn_fused
    import sr43_sac_ckpt
    try:
        import sr35_static_sconv_kv
    except ImportError:
        sr35_static_sconv_kv = None

    if rank == 0:
        print(
            "[a10_w4:start]",
            json.dumps({"run_mode": run_mode, "world": world, "seq_len": T, "wall_s": round(time.perf_counter() - t_proc0, 2)}),
            flush=True,
        )

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    common_kw = dict(
        device=device,
        rank=rank,
        world=world,
        seed=seed,
        lr_mult=lr_mult,
        ce_chunk_arg=ce_chunk_arg,
        mtp_cap_arg=mtp_cap_arg,
        compile_on=compile_on,
        ctok=ctok,
        surf_rows_all=surf_rows_all,
        phi_lut_gpu=phi_lut_gpu,
        has_conj_vocab=has_conj_vocab,
        stream=stream,
        T=T,
        M=M,
        OZ=OZ,
        CK=CK,
        LEX=LEX,
        inkling_ckpt=inkling_ckpt,
        sr43_sac_ckpt=sr43_sac_ckpt,
        InklingLoaderCls=InklingLoaderCls,
        ToolCallMTPAdapterCls=ToolCallMTPAdapterCls,
        step_wsd_schedule_fn=step_wsd_schedule_fn,
        compute_aux_schedules_fn=compute_aux_schedules_fn,
        t_proc0=t_proc0,
    )

    # 1. Stage 1: CUDA `0.0`-ULP + 5-step `ShardedInklingMuonH` `_version == 0` + `A4` live-storage suite
    s1 = run_stage1_unit_checks(
        device=device,
        rank=rank,
        world=world,
        M=M,
        OZ=OZ,
        inkling_ckpt=inkling_ckpt,
        inkling_static_sconv=inkling_static_sconv,
        sr43_sac_ckpt=sr43_sac_ckpt,
    )

    # 2. Stage 2: Non-checkpointed shapes (`130m`, `300m`, `520m` `checkpoint_loop=False` untouched)
    non_ckpt_summary: dict = {}
    if run_mode == "smoke":
        for sk in ("130m", "300m", "520m"):
            sp = LADDER_SHAPES[sk]
            mcfg_chk = _build_shape_mcfg(M, ctok, sp, 512)
            if bool(mcfg_chk["checkpoint_loop"]):
                raise AssertionError(f"{sk} expected checkpoint_loop=False")
            non_ckpt_summary[sk] = {"checkpoint_loop": False, "untouched": True}
        if rank == 0:
            print("[a10_w4:stage2_non_ckpt]", json.dumps(non_ckpt_summary), flush=True)
    else:
        for sk in ("130m", "300m", "520m"):
            sp = LADDER_SHAPES[sk]
            N_m = int(sp["micro"]) * T
            reset_and_configure_stack(
                device=device, rank=rank, world=world,
                M=M, OZ=OZ, inkling_ckpt=inkling_ckpt, inkling_sconv=inkling_sconv,
                inkling_static_sconv=inkling_static_sconv, inkling_attn_fused=inkling_attn_fused,
                sr43_sac_ckpt=sr43_sac_ckpt, sr35_static_sconv_kv=sr35_static_sconv_kv,
                shape_key=sk, attn_ks="gd_g1", enable_a4=False,
                hidden=int(sp["hidden"]), kv_heads=int(sp["kv_heads"]), head_dim=int(sp["head_dim"]),
                N_micro=N_m, compile_on=compile_on,
            )
            c0 = _run_ddp_arm(arm_label=f"{sk}_cand0", ckpt_mode="sac_plus", unpatch_ckpt=False, n_steps=35, warmup_steps=15, shape_key=sk, spec=sp, **common_kw)
            s0 = _run_ddp_arm(arm_label=f"{sk}_stock0", ckpt_mode="sac_plus", unpatch_ckpt=True, n_steps=35, warmup_steps=15, shape_key=sk, spec=sp, **common_kw)
            s1_arm = _run_ddp_arm(arm_label=f"{sk}_stock1", ckpt_mode="sac_plus", unpatch_ckpt=True, n_steps=35, warmup_steps=15, shape_key=sk, spec=sp, **common_kw)
            c1 = _run_ddp_arm(arm_label=f"{sk}_cand1", ckpt_mode="sac_plus", unpatch_ckpt=False, n_steps=35, warmup_steps=15, shape_key=sk, spec=sp, **common_kw)
            if c0["visits"]["custom_visits"] != 0 or c0["visits"]["split_visits"] != 0:
                raise AssertionError(f"Non-ckpt shape {sk} triggered inkling_ckpt: {c0['visits']}")
            base_ms = 0.5 * (s0["med_ms"] + s1_arm["med_ms"])
            cand_ms = 0.5 * (c0["med_ms"] + c1["med_ms"])
            non_ckpt_summary[sk] = {
                "base_ms": round(base_ms, 2),
                "cand_ms": round(cand_ms, 2),
                "speedup_x": round(base_ms / max(1e-9, cand_ms), 4),
                "peak_reserved_gib": c0["peak_reserved_gib"],
                "step1_dL": float(abs(c0["step1_loss"] - s0["step1_loss"])),
                "visits": c0["visits"],
            }
            if rank == 0:
                print(f"[a10_w4:non_ckpt_baab:{sk}]", json.dumps(non_ckpt_summary[sk]), flush=True)

    # 3A. `1.2B` (`18, 2048, 5696, 16/4, 128; 32, 1, split`) Worst-Case Calibration on `gd_a2` (no A4)
    # Skipped in `smoke` (`420 s` container cap) to avoid a second `1.2B` `torch.compile`; full run in `baab200`.
    sp12 = LADDER_SHAPES["1_2b"]
    calib_gda2: dict[str, dict] = {}
    if run_mode != "smoke":
        reset_and_configure_stack(
            device=device, rank=rank, world=world,
            M=M, OZ=OZ, inkling_ckpt=inkling_ckpt, inkling_sconv=inkling_sconv,
            inkling_static_sconv=inkling_static_sconv, inkling_attn_fused=inkling_attn_fused,
            sr43_sac_ckpt=sr43_sac_ckpt, sr35_static_sconv_kv=sr35_static_sconv_kv,
            shape_key="1_2b", attn_ks="gd_a2", enable_a4=False,
            hidden=int(sp12["hidden"]), kv_heads=int(sp12["kv_heads"]), head_dim=int(sp12["head_dim"]),
            N_micro=T, compile_on=compile_on,
        )
        for m_name in ("sac_full", "sac_plus_keepres", "sac_plus"):
            r_m = _run_ddp_arm(
                arm_label=f"gda2_wc_{m_name}",
                ckpt_mode=m_name,
                n_steps=4,
                warmup_steps=1,
                worst_case_batch=True,
                shape_key="1_2b",
                spec=sp12,
                **common_kw,
            )
            calib_gda2[m_name] = {
                "med_ms": r_m["med_ms"],
                "peak_alloc_gib": r_m["peak_alloc_gib"],
                "peak_reserved_gib": r_m["peak_reserved_gib"],
                "step1_loss": r_m["step1_loss"],
                "step1_dL_vs_sac_full": abs(r_m["step1_loss"] - calib_gda2["sac_full"]["step1_loss"]) if "sac_full" in calib_gda2 else 0.0,
            }
        if calib_gda2["sac_plus"]["peak_reserved_gib"] > 72.0:
            raise AssertionError(f"gd_a2 + sac_plus exceeded 72.0 GiB reserved cap: {calib_gda2['sac_plus']}")
        if rank == 0:
            print("[a10_w4:calib_12b_gda2]", json.dumps(calib_gda2), flush=True)

    # 3B. `1.2B` Live `step 35,983` Stack (`gd_a2 + host sac_full + A4`, `#aad67c1 #37` & `#dbc99fe #25`)
    has_a4 = sr35_static_sconv_kv is not None and hasattr(inkling_static_sconv, "static_sconv_res")
    reset_and_configure_stack(
        device=device, rank=rank, world=world,
        M=M, OZ=OZ, inkling_ckpt=inkling_ckpt, inkling_sconv=inkling_sconv,
        inkling_static_sconv=inkling_static_sconv, inkling_attn_fused=inkling_attn_fused,
        sr43_sac_ckpt=sr43_sac_ckpt, sr35_static_sconv_kv=sr35_static_sconv_kv,
        shape_key="1_2b", attn_ks="gd_a2", enable_a4=has_a4,
        hidden=int(sp12["hidden"]), kv_heads=int(sp12["kv_heads"]), head_dim=int(sp12["head_dim"]),
        N_micro=T, compile_on=compile_on,
    )

    calib_live_a4: dict[str, dict] = {}
    wc_steps = 3 if run_mode == "smoke" else 4
    for m_name in ("sac_full", "sac_plus_keepres", "sac_plus"):
        r_m = _run_ddp_arm(
            arm_label=f"live_gda2_a4_wc_{m_name}",
            ckpt_mode=m_name,
            n_steps=wc_steps,
            warmup_steps=1,
            worst_case_batch=True,
            shape_key="1_2b",
            spec=sp12,
            **common_kw,
        )
        calib_live_a4[m_name] = {
            "med_ms": r_m["med_ms"],
            "peak_alloc_gib": r_m["peak_alloc_gib"],
            "peak_reserved_gib": r_m["peak_reserved_gib"],
            "step1_loss": r_m["step1_loss"],
            "step1_dL_vs_sac_full": abs(r_m["step1_loss"] - calib_live_a4["sac_full"]["step1_loss"]) if "sac_full" in calib_live_a4 else 0.0,
        }
    if calib_live_a4["sac_plus"]["peak_reserved_gib"] > 72.0:
        raise AssertionError(f"gd_a2 + A4 + sac_plus exceeded 72.0 GiB cap: {calib_live_a4['sac_plus']}")
    if rank == 0:
        print("[a10_w4:calib_12b_live_gda2_a4]", json.dumps(calib_live_a4), flush=True)

    # 3C. Real-Stream Drift-Cancelled `BAAB` + Cross-Mode Checkpoint Boundary Resume on Live `gd_a2 + A4` Stack
    if run_mode == "smoke":
        # Symmetric 6-arm `[keepres_0, plus_0, base_0, base_1, plus_1, keepres_1]` (1 warmup + 4 timed = 5 steps/arm)
        k0 = _run_ddp_arm(arm_label="keepres_0", ckpt_mode="sac_plus_keepres", n_steps=5, warmup_steps=1, shape_key="1_2b", spec=sp12, **common_kw)
        p0 = _run_ddp_arm(arm_label="plus_0", ckpt_mode="sac_plus", n_steps=5, warmup_steps=1, shape_key="1_2b", spec=sp12, **common_kw)
        b0 = _run_ddp_arm(arm_label="base_sac_full_0", ckpt_mode="sac_full", n_steps=5, warmup_steps=1, save_ckpt_at_step=3, shape_key="1_2b", spec=sp12, **common_kw)
        b1 = _run_ddp_arm(arm_label="base_sac_full_1", ckpt_mode="sac_full", n_steps=5, warmup_steps=1, shape_key="1_2b", spec=sp12, **common_kw)
        p1 = _run_ddp_arm(arm_label="plus_1", ckpt_mode="sac_plus", n_steps=5, warmup_steps=1, shape_key="1_2b", spec=sp12, **common_kw)
        k1 = _run_ddp_arm(arm_label="keepres_1", ckpt_mode="sac_plus_keepres", n_steps=5, warmup_steps=1, shape_key="1_2b", spec=sp12, **common_kw)

        # Cross-mode step-3 -> 5 checkpoint boundary resume (`sac_full + A4` -> `sac_plus + A4`)
        res_arm = _run_ddp_arm(
            arm_label="resume_sac_full_to_sac_plus_s4_5",
            ckpt_mode="sac_plus",
            n_steps=2,
            warmup_steps=0,
            resume_from_ckpt=b0["ckpt"],
            start_step_1idx=4,
            shape_key="1_2b",
            spec=sp12,
            **common_kw,
        )
        res_d = (res_arm["losses"] - b0["losses"][3:]).abs()

        base_ms = 0.5 * (b0["med_ms"] + b1["med_ms"])
        plus_ms = 0.5 * (p0["med_ms"] + p1["med_ms"])
        keep_ms = 0.5 * (k0["med_ms"] + k1["med_ms"])
        baab_summary = {
            "stack": "gd_a2 + sac_full + A4 (live step-35983 stack)",
            "sac_full_ms": round(base_ms, 2),
            "sac_plus_ms": round(plus_ms, 2),
            "sac_plus_speedup_x": round(base_ms / max(1e-9, plus_ms), 4),
            "sac_plus_delta_ms": round(plus_ms - base_ms, 2),
            "sac_plus_keepres_ms": round(keep_ms, 2),
            "sac_plus_keepres_speedup_x": round(base_ms / max(1e-9, keep_ms), 4),
            "sac_plus_keepres_delta_ms": round(keep_ms - base_ms, 2),
            "peak_reserved_gib": {
                "sac_full": max(b0["peak_reserved_gib"], b1["peak_reserved_gib"]),
                "sac_plus": max(p0["peak_reserved_gib"], p1["peak_reserved_gib"]),
                "sac_plus_keepres": max(k0["peak_reserved_gib"], k1["peak_reserved_gib"]),
            },
            "pairs_sac_plus": [
                _summarize_pair("base_rerun", b0["losses"], b1["losses"]),
                _summarize_pair("plus_rerun", p0["losses"], p1["losses"]),
                _summarize_pair("plus0_vs_base0", p0["losses"], b0["losses"]),
                _summarize_pair("plus1_vs_base1", p1["losses"], b1["losses"]),
            ],
            "pairs_sac_plus_keepres": [
                _summarize_pair("keepres_rerun", k0["losses"], k1["losses"]),
                _summarize_pair("keepres0_vs_base0", k0["losses"], b0["losses"]),
                _summarize_pair("keepres1_vs_base1", k1["losses"], b1["losses"]),
            ],
            "resume_step3_to_6": {
                "step4_dL": float(res_d[0].item()),
                "max_dL": float(res_d.max().item()),
            },
        }
        b0["ckpt"] = None
        if rank == 0:
            print("[a10_w4:smoke_baab_12b_live]", json.dumps(baab_summary), flush=True)
    else:
        # Full 200-step 4-arm `BAAB = [cand_0, base_0, base_1, cand_1]` on live `gd_a2 + A4` stack (`#aad67c1 #32/#37`)
        c0 = _run_ddp_arm(arm_label=f"{cand_mode_200}_0", ckpt_mode=cand_mode_200, n_steps=200, warmup_steps=20, shape_key="1_2b", spec=sp12, **common_kw)
        b0 = _run_ddp_arm(arm_label="sac_full_0", ckpt_mode="sac_full", n_steps=200, warmup_steps=20, save_ckpt_at_step=100, shape_key="1_2b", spec=sp12, **common_kw)
        b1 = _run_ddp_arm(arm_label="sac_full_1", ckpt_mode="sac_full", n_steps=200, warmup_steps=20, shape_key="1_2b", spec=sp12, **common_kw)
        c1 = _run_ddp_arm(arm_label=f"{cand_mode_200}_1", ckpt_mode=cand_mode_200, n_steps=200, warmup_steps=20, shape_key="1_2b", spec=sp12, **common_kw)

        res_arm = _run_ddp_arm(
            arm_label=f"resume_sac_full_to_{cand_mode_200}_s101_105",
            ckpt_mode=cand_mode_200,
            n_steps=5,
            warmup_steps=0,
            resume_from_ckpt=b0["ckpt"],
            start_step_1idx=101,
            shape_key="1_2b",
            spec=sp12,
            **common_kw,
        )
        res_d = (res_arm["losses"] - b0["losses"][100:105]).abs()
        b0["ckpt"] = None

        if rank == 0:
            for i in range(200):
                lb0 = float(b0["losses"][i].item())
                lb1 = float(b1["losses"][i].item())
                lc0 = float(c0["losses"][i].item())
                lc1 = float(c1["losses"][i].item())
                print(
                    "[a10_w4:baab_step]",
                    json.dumps({
                        "step": i + 1,
                        "loss_b0": round(lb0, 6),
                        "loss_b1": round(lb1, 6),
                        "loss_c0": round(lc0, 6),
                        "loss_c1": round(lc1, 6),
                        "dL_base_rerun": round(abs(lb0 - lb1), 6),
                        "dL_cand_rerun": round(abs(lc0 - lc1), 6),
                        "dL_c0_b0": round(abs(lc0 - lb0), 6),
                        "dL_c1_b0": round(abs(lc1 - lb0), 6),
                        "dL_c0_b1": round(abs(lc0 - lb1), 6),
                        "dL_c1_b1": round(abs(lc1 - lb1), 6),
                        "ms_b0": round(b0["ms_steps"][i], 2),
                        "ms_b1": round(b1["ms_steps"][i], 2),
                        "ms_c0": round(c0["ms_steps"][i], 2),
                        "ms_c1": round(c1["ms_steps"][i], 2),
                    }),
                    flush=True,
                )

        base_ms = 0.5 * (b0["med_ms"] + b1["med_ms"])
        cand_ms = 0.5 * (c0["med_ms"] + c1["med_ms"])
        baab_summary = {
            "stack": "gd_a2 + sac_full + A4 (live step-35983 stack)",
            "cand_mode": cand_mode_200,
            "base_arms_ms": [b0["med_ms"], b1["med_ms"]],
            "cand_arms_ms": [c0["med_ms"], c1["med_ms"]],
            "base_mean_ms": round(base_ms, 2),
            "cand_mean_ms": round(cand_ms, 2),
            "speedup_x": round(base_ms / max(1e-9, cand_ms), 4),
            "delta_ms": round(cand_ms - base_ms, 2),
            "peak_alloc_gib": {
                "sac_full": max(b0["peak_alloc_gib"], b1["peak_alloc_gib"]),
                cand_mode_200: max(c0["peak_alloc_gib"], c1["peak_alloc_gib"]),
            },
            "peak_reserved_gib": {
                "sac_full": max(b0["peak_reserved_gib"], b1["peak_reserved_gib"]),
                cand_mode_200: max(c0["peak_reserved_gib"], c1["peak_reserved_gib"]),
            },
            "pairs": [
                _summarize_pair("base_rerun", b0["losses"], b1["losses"]),
                _summarize_pair("cand_rerun", c0["losses"], c1["losses"]),
                _summarize_pair("c0_vs_b0", c0["losses"], b0["losses"]),
                _summarize_pair("c1_vs_b0", c1["losses"], b0["losses"]),
                _summarize_pair("c0_vs_b1", c0["losses"], b1["losses"]),
                _summarize_pair("c1_vs_b1", c1["losses"], b1["losses"]),
            ],
            "resume_step100_to_105": {
                "step101_dL": float(res_d[0].item()),
                "max_dL": float(res_d.max().item()),
            },
        }
        if rank == 0:
            print("[a10_w4:baab200_12b_live]", json.dumps(baab_summary), flush=True)

    # 4. Full reset back to clean `v1_130m` state before clocked `130M` `train.py`
    del surf_rows_all, phi_lut_gpu
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    if hasattr(M, "_msg_gate_fn"):
        M._MSG_GATE = M._msg_gate_fn
    M.G2_EPILOGUE = False
    M.G2_KERNEL = False
    M.G2_BWD2 = 0
    OZ._muon_shard_c_row = OZ._muon_shard_step_row
    OZ._muon_shard_c_col = OZ._muon_shard_step_col
    OZ._muon_shard_c_row_wd = OZ._muon_shard_step_row_wd
    OZ._muon_shard_c_col_wd = OZ._muon_shard_step_col_wd
    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
    OZ._adamh_sh2_wd_c = OZ._adamh_sharded_part2_wd
    if hasattr(inkling_sconv, "set_mode"):
        inkling_sconv.set_mode(0)
    if hasattr(inkling_sconv, "FWD_IMPL"):
        inkling_sconv.FWD_IMPL.clear()
    if hasattr(inkling_sconv, "BWD_IMPL"):
        inkling_sconv.BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "BWD_IMPL"):
        inkling_static_sconv.BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
        inkling_static_sconv.RES3_BWD_IMPL.clear()
    sr43_sac_ckpt.reset_sac_compiled_helpers()
    sr43_sac_ckpt.clear_weight_cache()
    inkling_ckpt.set_mode("sac_plus")
    inkling_ckpt.set_kernel_set(None)
    for cname in ("_BOUNDS_CACHE", "_BOUNDS_OWNER", "_GL_STATE"):
        cobj = getattr(inkling_attn_fused, cname, None)
        if isinstance(cobj, dict):
            cobj.clear()

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    if world > 1 and dist.is_initialized():
        dist.barrier()

    out_all = {
        "run_mode": run_mode,
        "stage1": s1,
        "stage2_non_ckpt": non_ckpt_summary,
        "calib_12b_gda2": calib_gda2,
        "calib_12b_live_gda2_a4": calib_live_a4,
        "baab_12b_live": baab_summary,
        "pre_clock_wall_s": round(time.perf_counter() - t_proc0, 2),
    }
    if rank == 0:
        print("[a10_w4:done]", json.dumps({"run_mode": run_mode, "pre_clock_wall_s": out_all["pre_clock_wall_s"]}), flush=True)
    return out_all
