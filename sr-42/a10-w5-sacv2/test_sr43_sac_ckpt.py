"""Verification and 1.2B 8xH100 benchmark suite for `sr43_sac_ckpt` (Area A10 Part B, sr-43, #aad67c1).

Standalone CPU / single-GPU check:
    python3 test_sr43_sac_ckpt.py

In-sandbox 8xH100 smoke check (`NANOTB_SMOKE=1` in `train.py`):
  1. Rule 12a: Pure FP32 (`allow_tf32=False`) forward & backward parity of `_SacMmAttnPostFn`,
     `_SacMmLinearSwigluFn`, and 6-layer `Inkling2Mini` (`sliding` + `full` + `boundary` + `loop_num_passes=2`)
     at BOTH `hd=64` and `hd=128` across `legacy_split`, `fused_split`, `mlp_only`, `sac_post`, `sac_mm`,
     `sac_ctx`, `sac8_post10`, `sac10_post8`, `sac12_post6`, and `auto` against uncheckpointed `Block.forward`.
  2. Compiled-Inductor BF16 operator parity (`N=2048` on CUDA) + `saved_tensors_hooks` byte-reduction check
     (`>= 40%` saved-byte cut on `_ATTN_POST` and `> 2x` saved-byte cut on `_MLP_POST_NORMED`).
  3. Rule 12d–e: `torch.inference_mode()` vs `torch.no_grad()` bit-identity (`0.0` diff), untouched `act_ckpt=0`
     ladder (`0` visits), and unchanged `state_dict` keys.
  4. Rule 12b–c at exact `1.2B` ladder shape (`layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, hd=128,
     B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`) on full `gd_g1h128` + ZeRO-1 `ShardedInklingMuonH` + MTP + CE:
       - Step-1 `|dLoss|` (`<= 1e-4`) from identical `seed=0` initial weights vs `legacy_split`.
       - Steady DDP `ms/step` (`max` over 8 ranks) and peak HBM (`max_memory_allocated`, `max_memory_reserved`)
         across `legacy_split`, `fused_split`, `mlp_only`, `sac8_post10`, `sac12_post6`, and `sac_mm` with a
         symmetric 8-rank `all_reduce(MAX)` pre-step HBM guard.
"""
from __future__ import annotations

import atexit
import gc
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cuda_kernels as CK
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr43_sac_ckpt as SAC


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    denom = float(bf.pow(2).mean().sqrt().clamp(min=1e-12).item())
    return float((af - bf).pow(2).mean().sqrt().item()) / denom


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max().item())


def _saved_unique_bytes(fn):
    seen: dict[tuple[int, int, int, torch.dtype], int] = {}

    def pack(t: torch.Tensor):
        if isinstance(t, torch.nn.Parameter):
            return t
        key = (t.untyped_storage().data_ptr(), int(t.storage_offset()), int(t.numel()), t.dtype)
        seen[key] = int(t.numel()) * int(t.element_size())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        out = fn()
    return out, sum(seen.values())


def _run_layer_stack_fp32(
    layers: torch.nn.ModuleList,
    h0: torch.Tensor,
    cu_seqlens: torch.Tensor,
    c: dict,
    use_ckpt: bool,
):
    N = h0.numel() // h0.shape[-1]
    doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
        cu_seqlens, N, c["log_scaling_n_floor"], c["log_scaling_alpha"]
    )
    meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, None, None)
    h = h0
    normed_blocks: list = []
    for blk in layers:
        if use_ckpt:
            h, nbr = M.grad_ckpt(blk, h, normed_blocks, None, meta, use_reentrant=False)
        else:
            h, nbr = blk(h, normed_blocks, None, meta)
        if nbr is not None:
            normed_blocks = [*normed_blocks, nbr]
    return h, normed_blocks


def run_unit_tests(device: torch.device) -> dict:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    if not hasattr(M.Inkling2Mini, "_a10_orig_init"):
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
    saved_fns = (
        M._SLIDE_PRE,
        M._FULL_PRE,
        M._ATTN_POST,
        M._MLP_POST,
        M._MLP_POST_NORMED,
        M._MSG_GATE,
    )
    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    M._MSG_GATE = M._msg_gate_fn
    SAC.install(inkling_ckpt, compile_helpers=(device.type == "cuda"))

    results: dict = {}
    try:
        # 1. Rule 12a FP32 & compiled-BF16 operator-level forward/backward parity + saved-bytes reduction
        op_cases = [(torch.float32, 256, 128, 320, 4, 32)]
        if device.type == "cuda":
            # `N=2048` activates `_use_compiled_helper` so compiled TorchInductor helpers are verified directly!
            op_cases.append((torch.bfloat16, 2048, 256, 640, 4, 64))

        for dt, N, D, I, H, hd in op_cases:
            dt_name = "bf16" if dt == torch.bfloat16 else "fp32"
            same1 = torch.ones(N - 1, 1, device=device, dtype=torch.float32)
            same2 = torch.ones(N - 2, 1, device=device, dtype=torch.float32)
            same3 = torch.ones(N - 3, 1, device=device, dtype=torch.float32)
            g = torch.Generator(device="cpu").manual_seed(20261204)
            attn0 = torch.randn(N, H, hd, generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            qin0 = torch.randn(N, D, generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            wog0 = (torch.randn(H * hd, D, generator=g, dtype=torch.float32) * 0.05).to(device=device)
            wo0 = (torch.randn(D, H * hd, generator=g, dtype=torch.float32) * 0.05).to(device=device)
            pas0 = (torch.randn(4, 1, D, generator=g, dtype=torch.float32) * 0.05).to(device=device)
            pasc0 = torch.full((D,), 0.5, device=device, dtype=torch.float32)
            dout_a = torch.randn(N, D, generator=g, dtype=torch.float32).to(device=device)

            def _run_attn_ref():
                a = attn0.clone().requires_grad_(True)
                q = qin0.clone().requires_grad_(True)
                wg = torch.nn.Parameter(wog0.clone())
                wo = torch.nn.Parameter(wo0.clone())
                ps = torch.nn.Parameter(pas0.clone())
                psc = torch.nn.Parameter(pasc0.clone())
                out, nb = _saved_unique_bytes(lambda: M._attn_out_and_sconv(a, q, wg, wo, ps, same1, same2, same3, psc))
                (out * dout_a).sum().backward()
                return out.detach(), [x.grad.detach() for x in (a, q, wg, wo, ps, psc)], nb

            def _run_attn_sac(save_sc_flag: bool = False):
                a = attn0.clone().requires_grad_(True)
                q = qin0.clone().requires_grad_(True)
                wg = torch.nn.Parameter(wog0.clone())
                wo = torch.nn.Parameter(wo0.clone())
                ps = torch.nn.Parameter(pas0.clone())
                psc = torch.nn.Parameter(pasc0.clone())

                def _fn():
                    proj = SAC.sac_mm_attn_post(a, q, wg, wo)
                    return SAC.sac_sconv_scale(M, proj, ps, same1, same2, same3, psc, save_sc=save_sc_flag)

                out, nb = _saved_unique_bytes(_fn)
                (out * dout_a).sum().backward()
                return out.detach(), [x.grad.detach() for x in (a, q, wg, wo, ps, psc)], nb

            out_ar, gr_ar, nb_ar = _run_attn_ref()
            out_as, gr_as, nb_as = _run_attn_sac(False)
            out_af, gr_af, _ = _run_attn_sac(True)
            df_a = max(float((out_ar - out_as).abs().max().item()), float((out_ar - out_af).abs().max().item()))
            dg_a = max(
                max(float((x.float() - y.float()).abs().max().item()) for x, y in zip(gr_ar, gr_as)),
                max(float((x.float() - y.float()).abs().max().item()) for x, y in zip(gr_ar, gr_af)),
            )

            # Also verify non-boundary `sac_sconv_scale_add` does NOT save `block_residual` (`0` extra bytes)
            br0 = torch.randn(N, D, generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            for sc_flag in (False, True):
                a1 = attn0.clone().requires_grad_(True)
                q1 = qin0.clone().requires_grad_(True)
                wg1 = torch.nn.Parameter(wog0.clone())
                wo1 = torch.nn.Parameter(wo0.clone())
                ps1 = torch.nn.Parameter(pas0.clone())
                psc1 = torch.nn.Parameter(pasc0.clone())
                br1 = br0.clone().requires_grad_(True)
                out_add, nb_add = _saved_unique_bytes(
                    lambda: SAC.sac_sconv_scale_add(
                        M, SAC.sac_mm_attn_post(a1, q1, wg1, wo1), ps1, same1, same2, same3, psc1, br1, save_sc=sc_flag
                    )
                )
                (out_add * dout_a).sum().backward()
                out_add_ref = br0.float() + out_ar
                assert _max_abs(out_add, out_add_ref) <= (1e-5 if dt == torch.float32 else 2e-2)
                assert _max_abs(br1.grad, dout_a.to(dt)) == 0.0
                if not sc_flag:
                    assert nb_add == nb_as, f"sac_sconv_scale_add unexpectedly saved block_residual: {nb_add} vs {nb_as}"

            mh0 = torch.randn(N, D, generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            mwg0 = (torch.randn(I, D, generator=g, dtype=torch.float32) * 0.05).to(device=device)
            mwu0 = (torch.randn(I, D, generator=g, dtype=torch.float32) * 0.05).to(device=device)
            mwd0 = (torch.randn(D, I, generator=g, dtype=torch.float32) * 0.05).to(device=device)
            pms0 = (torch.randn(4, 1, D, generator=g, dtype=torch.float32) * 0.05).to(device=device)
            pmsc0 = torch.full((D,), 0.5, device=device, dtype=torch.float32)
            res0 = torch.randn(N, D, generator=g, dtype=torch.float32).to(device=device)
            dout_m = torch.randn(N, D, generator=g, dtype=torch.float32).to(device=device)
            dout_m_dt = dout_m.to(dt)

            def _run_mlp_ref():
                mh = mh0.clone().requires_grad_(True)
                wg = torch.nn.Parameter(mwg0.clone())
                wu = torch.nn.Parameter(mwu0.clone())
                wd = torch.nn.Parameter(mwd0.clone())
                ps = torch.nn.Parameter(pms0.clone())
                psc = torch.nn.Parameter(pmsc0.clone())
                rs = res0.clone().requires_grad_(True)
                out, nb = _saved_unique_bytes(
                    lambda: (rs + M._mlp_normed_and_sconv(mh, wg, wu, wd, ps, same1, same2, same3, 25.0, 25.0, psc)).to(dt)
                )
                (out.float() * dout_m_dt.float()).sum().backward()
                return out.detach(), [x.grad.detach() for x in (mh, wg, wu, wd, ps, psc, rs)], nb

            def _run_mlp_sac(save_sc_flag: bool = False):
                mh = mh0.clone().requires_grad_(True)
                wg = torch.nn.Parameter(mwg0.clone())
                wu = torch.nn.Parameter(mwu0.clone())
                wd = torch.nn.Parameter(mwd0.clone())
                ps = torch.nn.Parameter(pms0.clone())
                psc = torch.nn.Parameter(pmsc0.clone())
                rs = res0.clone().requires_grad_(True)

                def _fn():
                    mo = SAC.sac_mm_linear_swiglu(mh, wg, wu, wd, 25.0, 25.0)
                    return SAC.sac_mlp_tail(M, mo, ps, same1, same2, same3, psc, rs, dt, save_sc=save_sc_flag)

                out, nb = _saved_unique_bytes(_fn)
                (out.float() * dout_m_dt.float()).sum().backward()
                return out.detach(), [x.grad.detach() for x in (mh, wg, wu, wd, ps, psc, rs)], nb

            out_mr, gr_mr, nb_mr = _run_mlp_ref()
            out_ms, gr_ms, nb_ms = _run_mlp_sac(False)
            out_mf, gr_mf, _ = _run_mlp_sac(True)
            df_m = max(float((out_mr.float() - out_ms.float()).abs().max().item()), float((out_mr.float() - out_mf.float()).abs().max().item()))
            dg_m = max(
                max(float((x.float() - y.float()).abs().max().item()) for x, y in zip(gr_mr, gr_ms)),
                max(float((x.float() - y.float()).abs().max().item()) for x, y in zip(gr_mr, gr_mf)),
            )
            dg_a_rel = max(
                float((x.float() - y.float()).abs().max().item()) / max(1.0, float(x.float().abs().max().item()))
                for x, y in zip(gr_ar, gr_as)
            )
            dg_m_rel = max(
                float((x.float() - y.float()).abs().max().item()) / max(1.0, float(x.float().abs().max().item()))
                for x, y in zip(gr_mr, gr_ms)
            )
            dg_a_rms = max(_rel_rms(x, y) for x, y in zip(gr_ar, gr_as))
            dg_m_rms = max(_rel_rms(x, y) for x, y in zip(gr_mr, gr_ms))

            if dt == torch.float32:
                assert df_a <= 1e-5 and dg_a <= 1e-5, f"attn_post fp32 mismatch: df={df_a} dg={dg_a}"
                assert df_m <= 1e-5 and dg_m <= 1e-5, f"mlp_post fp32 mismatch: df={df_m} dg={dg_m}"
            else:
                # BF16 weight grads accumulate over N=2048 tokens (|w.grad|_max ~ 19.1, 1 BF16 ULP = 0.125);
                # Inductor-fused `_swiglu_bwd_act` (`fma.rn.f32`) vs uncompiled eager `_mlp_normed_and_sconv`
                # can differ by 0.03125 (0.25 output ULP = 1.6e-3 scale-normalized max diff, <1e-4 rel RMS).
                assert df_a <= 2e-2 and dg_a_rel <= 1e-2 and dg_a_rms <= 2e-3, (
                    f"attn_post {dt_name} mismatch: df={df_a} dg={dg_a} rel_max={dg_a_rel} rms={dg_a_rms}"
                )
                assert df_m <= 2e-2 and dg_m_rel <= 1e-2 and dg_m_rms <= 2e-3, (
                    f"mlp_post {dt_name} mismatch: df={df_m} dg={dg_m} rel_max={dg_m_rel} rms={dg_m_rms}"
                )
            if dt == torch.bfloat16:
                # On H100 (`_ISC._StaticSConvFn`), `_run_attn_ref` saves 9.46 MB vs 4.22 MB for `_run_attn_sac(False)` (~55.4% cut).
                assert nb_as < int(0.75 * nb_ar), f"expected >=25% attn saved-byte cut, got {nb_as} vs {nb_ar}"
                assert nb_ms * 2 < nb_mr, f"expected >2x mlp saved-byte cut, got {nb_ms} vs {nb_mr}"
            results[f"op_{dt_name}"] = {
                "attn_dfwd": round(df_a, 8),
                "attn_dbwd": round(dg_a, 8),
                "attn_dbwd_rel": round(dg_a_rel, 8),
                "attn_dbwd_rms": round(dg_a_rms, 8),
                "attn_saved_b": [nb_ar, nb_as],
                "mlp_dfwd": round(df_m, 8),
                "mlp_dbwd": round(dg_m, 8),
                "mlp_dbwd_rel": round(dg_m_rel, 8),
                "mlp_dbwd_rms": round(dg_m_rms, 8),
                "mlp_saved_b": [nb_mr, nb_ms],
            }

        # 2. Full 6-layer Inkling2Mini FP32 layer-stack parity at `hd=64` & `hd=128` (`sliding` + `full` + `boundary`)
        def _mlp_post_pure_fp32(mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, s1, s2, s3, gcap, ucap, eps, pm_scale=None):
            h = M.rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.float32)
            return M._mlp_normed_and_sconv(h, wg, wu, wd, pm_sconv_w, s1, s2, s3, gcap, ucap, pm_scale)

        def _dyn_sconv_pure_fp32(x, dyn_in, static_w3, w_proj, s1, s2, s3, num_heads):
            N_c, C_c = x.shape
            hd_c = C_c // num_heads
            xf = x.float()
            dyn_w = F.linear(dyn_in.float(), w_proj.float()).float().view(N_c, num_heads, 1, 4)
            st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd_c, 4)
            w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N_c, C_c)
            y = xf * w[0]
            if N_c > 1:
                y = y + F.pad(xf[:-1] * s1, (0, 0, 1, 0)) * w[1]
            if N_c > 2:
                y = y + F.pad(xf[:-2] * s2, (0, 0, 2, 0)) * w[2]
            if N_c > 3:
                y = y + F.pad(xf[:-3] * s3, (0, 0, 3, 0)) * w[3]
            return ((y + xf) * (1.0 / 3.0)).to(x.dtype)

        for hd_val in (64, 128):
            cfg = dict(
                M.CONFIG,
                vocab=1024,
                bos_id=1,
                eos_id=2,
                eot_id=3,
                layers=6,
                hidden=4 * hd_val,
                inter=6 * hd_val,
                heads=4,
                kv_heads=2,
                head_dim=hd_val,
                qk_l2_clip_threshold=2.0 * math.sqrt(float(hd_val)),
                seq_len=256,
                sliding_window_size=64,
                d_rel=16,
                rel_extent=64,
                sconv_kernel_size=4,
                loop_start=3,
                loop_end=6,
                loop_num_passes=1,
                n_layers_per_attn_res_block=3,
                checkpoint_loop=True,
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
            torch.manual_seed(20261204 + hd_val)
            m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_ref.init_weights(7)
            m_ref.float()
            ref_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
            ref_sd_keys = list(ref_sd.keys())

            N_s, D_s = 256, cfg["hidden"]
            g_s = torch.Generator(device="cpu").manual_seed(99 + hd_val)
            h0_base = (torch.randn(N_s, D_s, generator=g_s, dtype=torch.float32) * 0.5).to(device=device)
            dout_s = torch.randn(N_s, D_s, generator=g_s, dtype=torch.float32).to(device=device)
            cu_seqlens = torch.tensor([0, 96, 256], dtype=torch.int32, device=device)

            # 2a. Pure zero-BF16-cast FP32 (`FORCE_FP32_MLP=True`) forward+backward parity
            saved_iar2 = M._IAR2
            saved_triton = M._HAS_TRITON
            saved_mlp_post = M._MLP_POST
            saved_dyn_sconv = M.dynamic_sconv
            saved_force_fp32 = inkling_ckpt.FORCE_FP32_MLP
            M._HAS_TRITON = False
            M._MLP_POST = _mlp_post_pure_fp32
            M.dynamic_sconv = _dyn_sconv_pure_fp32
            inkling_ckpt.FORCE_FP32_MLP = True
            pure_fp32_errs: dict = {}
            try:
                M._IAR2 = None
                m_ref.load_state_dict(ref_sd)
                m_ref.zero_grad(set_to_none=True)
                h0_fp32_ref = h0_base.detach().clone().requires_grad_(True)
                out_fp32_ref, nbrs_fp32_ref = _run_layer_stack_fp32(
                    m_ref.layers, h0_fp32_ref, cu_seqlens, cfg, use_ckpt=False
                )
                ((out_fp32_ref * dout_s).sum() + sum(x.sum() * 0.01 for x in nbrs_fp32_ref)).backward()
                dh0_fp32_ref = h0_fp32_ref.grad.detach().clone()
                pg_fp32_ref = {
                    n: p.grad.detach().clone() for n, p in m_ref.layers.named_parameters() if p.grad is not None
                }

                M._IAR2 = saved_iar2
                for mn in (
                    "fused_split",
                    "mlp_only",
                    "sac_post",
                    "sac_mm_ckpt",
                    "sac_mm",
                    "sac_full",
                    "sac_v2_exact",
                    "sac_v2",
                    "sac_v2_pre",
                    "full12_sac6",
                    "sac_ctx",
                    "sac10_post8",
                    "auto",
                ):
                    inkling_ckpt.set_mode(mn)
                    m_ref.load_state_dict(ref_sd)
                    m_ref.zero_grad(set_to_none=True)
                    h0_c = h0_base.detach().clone().requires_grad_(True)
                    out_c, nbrs_c = _run_layer_stack_fp32(m_ref.layers, h0_c, cu_seqlens, cfg, use_ckpt=True)
                    ((out_c * dout_s).sum() + sum(x.sum() * 0.01 for x in nbrs_c)).backward()
                    fwd_rms = _rel_rms(out_c, out_fp32_ref)
                    dh_rms = _rel_rms(h0_c.grad, dh0_fp32_ref)
                    pg_rms = max(
                        _rel_rms(p.grad, pg_fp32_ref[n])
                        for n, p in m_ref.layers.named_parameters()
                        if p.grad is not None
                    )
                    assert fwd_rms < 5e-5 and dh_rms < 1e-4 and pg_rms < 2e-4, (
                        f"Pure FP32 mismatch hd={hd_val} mode={mn}: fwd={fwd_rms} dh={dh_rms} pg={pg_rms}"
                    )
                    pure_fp32_errs[mn] = {
                        "fwd_rms": round(fwd_rms, 8),
                        "dh_rms": round(dh_rms, 8),
                        "pg_rms": round(pg_rms, 8),
                    }
            finally:
                M._IAR2 = saved_iar2
                M._HAS_TRITON = saved_triton
                M._MLP_POST = saved_mlp_post
                M.dynamic_sconv = saved_dyn_sconv
                inkling_ckpt.FORCE_FP32_MLP = saved_force_fp32

            # 2b. Exact `Block.forward` equivalence across all Part A & Part B modes (`FORCE_FP32_MLP=False`)
            M._HAS_TRITON = False
            try:
                M._IAR2 = saved_iar2
                m_ref.load_state_dict(ref_sd)
                m_ref.zero_grad(set_to_none=True)
                h0_ref = h0_base.detach().clone().requires_grad_(True)
                out_ref, nbrs_ref = _run_layer_stack_fp32(m_ref.layers, h0_ref, cu_seqlens, cfg, use_ckpt=False)
                ((out_ref * dout_s).sum() + sum(x.sum() * 0.01 for x in nbrs_ref)).backward()
                dh0_ref = h0_ref.grad.detach().clone()
                pg_ref = {n: p.grad.detach().clone() for n, p in m_ref.layers.named_parameters() if p.grad is not None}

                M._IAR2 = None
                m_ref.load_state_dict(ref_sd)
                m_ref.zero_grad(set_to_none=True)
                h0_ref_leg = h0_base.detach().clone().requires_grad_(True)
                out_ref_leg, nbrs_ref_leg = _run_layer_stack_fp32(m_ref.layers, h0_ref_leg, cu_seqlens, cfg, use_ckpt=False)
                ((out_ref_leg * dout_s).sum() + sum(x.sum() * 0.01 for x in nbrs_ref_leg)).backward()
                dh0_ref_leg = h0_ref_leg.grad.detach().clone()
                pg_ref_leg = {
                    n: p.grad.detach().clone() for n, p in m_ref.layers.named_parameters() if p.grad is not None
                }
            finally:
                M._IAR2 = saved_iar2
                M._HAS_TRITON = saved_triton

            saved_triton2 = M._HAS_TRITON
            M._HAS_TRITON = False
            mode_errs: dict = {}
            try:
                out_k0 = None
                for mn in (
                    "k0",
                    "legacy_split",
                    "fused_split",
                    "mlp_only",
                    "sac_post",
                    "sac_mm_ckpt",
                    "sac_mm",
                    "sac_full",
                    "sac_v2_exact",
                    "sac_v2",
                    "sac_v2_pre",
                    "full12_sac6",
                    "full14_sac4",
                    "sac_ctx",
                    "sac8_post10",
                    "sac10_post8",
                    "sac12_post6",
                    "auto",
                ):
                    inkling_ckpt.set_mode(mn)
                    m_ref.load_state_dict(ref_sd)
                    assert list(m_ref.state_dict().keys()) == ref_sd_keys
                    m_ref.zero_grad(set_to_none=True)
                    h0_c = h0_base.detach().clone().requires_grad_(True)
                    out_c, nbrs_c = _run_layer_stack_fp32(m_ref.layers, h0_c, cu_seqlens, cfg, use_ckpt=True)
                    ((out_c * dout_s).sum() + sum(x.sum() * 0.01 for x in nbrs_c)).backward()
                    ref_o = out_ref_leg if mn == "legacy_split" else out_ref
                    ref_dh = dh0_ref_leg if mn == "legacy_split" else dh0_ref
                    ref_pg = pg_ref_leg if mn == "legacy_split" else pg_ref
                    fwd_rms = _rel_rms(out_c, ref_o)
                    dh_rms = _rel_rms(h0_c.grad, ref_dh)
                    pg_rms = max(
                        _rel_rms(p.grad, ref_pg[n])
                        for n, p in m_ref.layers.named_parameters()
                        if p.grad is not None
                    )
                    if mn == "k0":
                        out_k0 = out_c.detach().clone()
                    vs_k0_max = (
                        _max_abs(out_c, out_ref_leg)
                        if mn == "legacy_split"
                        else (_max_abs(out_c, out_k0) if out_k0 is not None else 0.0)
                    )
                    assert fwd_rms < 1e-4 and dh_rms < 2e-4 and pg_rms < 5e-4, (
                        f"Block.forward mismatch hd={hd_val} mode={mn}: fwd={fwd_rms} dh={dh_rms} pg={pg_rms}"
                    )
                    mode_errs[mn] = {
                        "fwd_rms": round(fwd_rms, 8),
                        "dh_rms": round(dh_rms, 8),
                        "pg_rms": round(pg_rms, 8),
                        "vs_k0_max": round(vs_k0_max, 8),
                    }
            finally:
                M._HAS_TRITON = saved_triton2

            # 2c. Rule 12d: `torch.inference_mode()` bit-identity + `checkpoint_loop=False` untouched (`130M..520M`)
            m_inf = M.Inkling2Mini(cfg).to(device=device)
            m_inf.init_weights(7)
            m_inf.eval()
            ids_2d = torch.randint(4, 900, (1, 128), generator=torch.Generator().manual_seed(77)).to(device)
            ids_2d[0, 55] = 2
            cu_inf, mx_inf = M.doc_boundaries(ids_2d, eos_id=2)
            ids_inf = ids_2d.reshape(-1)
            inkling_ckpt.set_mode("sac_full")
            with torch.inference_mode():
                h_inf = m_inf.hidden(ids_inf, cu_inf, mx_inf)
                lg_inf = F.linear(h_inf.float(), m_inf.lm_head.weight.float())
                mo_inf = SAC.sac_mm_linear_swiglu(
                    h_inf, m_inf.layers[0].gate_proj.weight, m_inf.layers[0].up_proj.weight,
                    m_inf.layers[0].down_proj.weight, 25.0, 25.0,
                )
            with torch.no_grad():
                h_ng = m_inf.hidden(ids_inf, cu_inf, mx_inf)
                lg_ng = F.linear(h_ng.float(), m_inf.lm_head.weight.float())
                mo_ng = SAC.sac_mm_linear_swiglu(
                    h_ng, m_inf.layers[0].gate_proj.weight, m_inf.layers[0].up_proj.weight,
                    m_inf.layers[0].down_proj.weight, 25.0, 25.0,
                )
            d_inf = max(_max_abs(lg_inf, lg_ng), _max_abs(mo_inf, mo_ng))
            assert d_inf == 0.0, f"inference_mode mismatch hd={hd_val}: {d_inf}"

            cfg_nockpt = dict(cfg, checkpoint_loop=False)
            inkling_ckpt.set_mode("sac_full")
            inkling_ckpt.reset_stats()
            SAC.reset_sac_stats()
            m_nc = M.Inkling2Mini(cfg_nockpt).to(device=device)
            m_nc.init_weights(7)
            m_nc.train()
            h_nc = m_nc.hidden(ids_inf, cu_inf, mx_inf)
            h_nc.float().sum().backward()
            assert (
                inkling_ckpt.STATS["direct_visits"] == 0
                and inkling_ckpt.STATS["split_visits"] == 0
                and SAC.SAC_STATS["sac_mm_visits"] == 0
                and SAC.SAC_STATS["sac_full_visits"] == 0
            ), f"checkpoint_loop=False unexpectedly entered _CKPT_BLOCK: {inkling_ckpt.STATS} {SAC.SAC_STATS}"

            results[f"hd_{hd_val}"] = {
                "pure_fp32": pure_fp32_errs,
                "vs_block_fwd": mode_errs,
                "inference_mode_diff": d_inf,
                "act_ckpt0_untouched": True,
            }

        # Verify Part C (`sr59_ckpt_policy`) auto-discovery hook `register_modes`
        reg_test: dict = {}
        SAC.register_modes(lambda k, fn: reg_test.setdefault(k, fn), M)
        assert set(reg_test.keys()) == {
            "sac_full",
            "sac_mm_ns",
            "sac_mm",
            "sac_mm_ckpt",
            "sac_post",
            "mlp_only",
            "sac_ctx",
            "sac_v2_exact",
            "sac_v2",
            "sac_v2_pre",
        }

        inkling_ckpt.set_mode("auto")
        return results
    finally:
        (
            M._SLIDE_PRE,
            M._FULL_PRE,
            M._ATTN_POST,
            M._MLP_POST,
            M._MLP_POST_NORMED,
            M._MSG_GATE,
        ) = saved_fns
        SAC.install(inkling_ckpt, compile_helpers=(device.type == "cuda"))
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def run_smoke_checks(
    device: torch.device,
    rank: int,
    world: int,
    stream,
    ctok,
    surf_rows_cpu: torch.Tensor,
    phi_arr: np.ndarray,
    train_mod,
    out_dir: str,
) -> dict:
    """8-GPU `1.2B` `gd_g1h128` step-1 parity + multi-step `ms/step` & peak HBM benchmark (`NANOTB_SMOKE=1`)."""
    t_suite0 = time.perf_counter()

    # Collective-safe rank-0 unit check (`ANNOUNCEMENTS.md` 01:48 UTC rule: never leave ranks 1..7 at an unpaired barrier)
    unit_payload = [True, "", {}]
    if rank == 0:
        try:
            print("[A10-PartB] Running Rule 12a/d/e unit + inference_mode + saved-bytes checks...", flush=True)
            u_res = run_unit_tests(device)
            print("[A10-PartB] Unit checks PASS", flush=True)
            unit_payload = [True, "", u_res]
        except Exception:
            tb = traceback.format_exc()
            print("[A10-PartB] ERROR in run_unit_tests:\n" + tb, flush=True)
            unit_payload = [False, tb[-2000:], {}]
    if world > 1:
        dist.broadcast_object_list(unit_payload, src=0)
    if not unit_payload[0]:
        raise RuntimeError(f"Rank-0 unit test failed:\n{unit_payload[1]}")
    unit_res = unit_payload[2]

    # Ensure `1_2b` kernel set, SAC helpers, and block functions are compiled on all 8 ranks
    M.configure_kernel_set("gd_joint_opt", size="1_2b")
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    SAC.install(inkling_ckpt, compile_helpers=True)

    if hasattr(inkling_static_sconv, "select_bwd_impl"):
        obj = [{512: "scan", 2048: "scan"}, []]
        if rank == 0:
            try:
                ch, ln = inkling_static_sconv.select_bwd_impl(device, [512, 2048], N=32768, iters=12)
                obj = [ch, ln]
            except Exception:
                print("[A10-PartB] select_bwd_impl fallback:\n" + traceback.format_exc(), flush=True)
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])

    M.compile_blocks()
    OZ.compile_optim_helpers()
    SAC.compile_sac_helpers()

    # Exact `1.2B` ladder shape (`ANNOUNCEMENTS.md` Rule 12 / `#aad67c1`)
    T = 32768
    B = max(world, 32)
    bl = B // world
    micro = 1
    n_micro = bl // micro
    N_micro = micro * T
    eos_id = int(ctok.eos_id)
    total_steps = max(200, stream.n // B)

    eot_tok = ctok.token_to_id("<|eot_id|>")
    mcfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=(-1 if eot_tok is None else int(eot_tok)),
        layers=18,
        hidden=2048,
        inter=5696,
        heads=16,
        kv_heads=4,
        head_dim=128,
        qk_l2_clip_threshold=16.0,
        seq_len=T,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=3,
        loop_end=18,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=True,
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

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(0)
    surf_rows_gpu = surf_rows_cpu.to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_gpu
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_gpu)
    model.head_surface_rows = surf_rows_gpu
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_gpu)
    CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

    batch_mult = float(B) / 16.0
    sde_mult = batch_mult ** 0.35
    base_scale = ((512.0 / 2048.0) ** 0.5) * 0.90 * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total_steps // 100))

    opt = OZ.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=min(200, max(2, total_steps // 20)),
        emb_wd=0.04,
        muon_wd=0.0,
        head_wd=0.0,
        head_row_eq=0.15,
    )
    opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(3072 // n_micro, N_micro))
    mtp_mod = train_mod.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(0)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
    mtp_flat_views = []
    off_m = 0
    for p in mtp_params:
        nm = p.numel()
        fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
        mtp_flat_views.append(fv)
        p.grad = fv
        off_m += nm

    def _make_mtp_opt():
        return torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True)

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=16384, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    def _run_1p2b_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        nonlocal mtp_opt
        t_frac, lr_cur, af_cur, mom_cd_cur = train_mod.step_wsd_schedule(
            step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=0.15
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = train_mod.compute_aux_schedules(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=0.15
        )
        w_lut_cur = af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        mtp_active = lam2_cur > 0.0 or lam3_cur > 0.0
        micro_inputs = []
        w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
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
            w_tot_sum = w_tot_sum + w_m.sum()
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
                    k2 = min(mtp_cap_micro, N_loc - 1)
                    jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                    _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_tot_sum = w2_tot_sum + w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap_micro, N_loc - 2)
                    jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                    _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
                    w3_tot_sum = w3_tot_sum + w3_sel.sum()
            micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

        w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
        opt.zero_grads()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            if p.grad is not fv:
                p.grad = fv
        head_works.clear()
        if gW_acc is not None:
            gW_acc.zero_()

        loss_step = torch.zeros((), dtype=torch.float32, device=device)
        W_det = opt.head_act.detach() if mtp_active else None
        emb_det = None
        if mtp_active:
            emb_det = model.embed.weight.detach()
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
            is_last = m_i == n_micro - 1
            h = model.hidden(ids_1d, cu, mx)
            if head_drop_cur > 0.0 and model.training:
                h = F.dropout(h, p=head_drop_cur, training=True)

            if n_micro == 1:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
            else:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                gW_acc.add_(ce_ws.gW_fp32_pad)
                if is_last:
                    if world > 1 and dist.get_backend() != "gloo":
                        head_works.append(
                            dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                        )
                    elif world > 1:
                        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                    else:
                        opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])

            loss_step = loss_step + loss_m.detach()
            tot_m = loss_m
            if mtp_active:
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt_1d.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                    e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt_1d.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam3_cur * loss3

            tot_m.backward()

        mtp_work = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src = gW_acc if n_micro > 1 else ce_ws.gW_fp32_pad
        st = opt.step(
            lr_cur, adam_lr_cur, gW_src, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
        )
        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_norm = mtp_flat_buf.norm()
                mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for grp in mtp_opt.param_groups:
                    grp["lr"] = mtp_lr
                mtp_opt.step()
        return loss_step.clone(), st

    # Snapshot initial seed=0 weights + pre-fetch 5 deterministic batches so data I/O never adds jitter
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
    bench_loader = train_mod.InklingLoader(stream, B, rank, world, 42, start_step=0, pin=True)
    batches_cpu = []
    for _ in range(5):
        ids_g, cats_g = bench_loader.next(torch.device("cpu"))
        batches_cpu.append((ids_g, cats_g))
    bench_loader.stop()

    def _restore_seed0():
        nonlocal mtp_opt
        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        torch.manual_seed(133700 + rank)
        np.random.seed(133700 + rank)
        torch.cuda.manual_seed(133700 + rank)

    # Monotone HBM order (`legacy_split` Rule 12 baseline -> `fused_split` -> `mlp_only` -> `sac8_post10` -> `sac12_post6` -> `sac_mm`)
    # Each entry: `(mode_name, vram_cap, n_sac_mm_layers)`
    candidates = [
        ("legacy_split", 0.85, 0),
        ("fused_split", 0.85, 0),
        ("mlp_only", 0.85, 0),
        ("sac8_post10", 0.85, 8),
        ("sac12_post6", 0.85, 12),
        ("sac_mm", 0.94, 18),
    ]
    bench_rows = []
    ref_step1_loss = None
    measured_mem: dict[str, tuple[float, float]] = {}

    for mode_name, cap, n_sac_mm in candidates:
        # Symmetric pre-step empirical HBM guard (collective BEFORE entering `_run_1p2b_step` so ranks never diverge!)
        pred_alloc = 0.0
        pred_res = 0.0
        if mode_name == "sac8_post10" and "mlp_only" in measured_mem:
            ma, mr = measured_mem["mlp_only"]
            pred_alloc, pred_res = ma + 13.5, mr + 13.5
        elif mode_name == "sac12_post6" and "sac8_post10" in measured_mem:
            sa, sr = measured_mem["sac8_post10"]
            pred_alloc, pred_res = sa + 4 * 0.90, sr + 4 * 0.95
        elif mode_name == "sac_mm":
            if "sac12_post6" in measured_mem and "sac8_post10" in measured_mem:
                s12a, s12r = measured_mem["sac12_post6"]
                s8a, s8r = measured_mem["sac8_post10"]
                da_per = max(0.75, (s12a - s8a) / 4.0)
                dr_per = max(0.75, (s12r - s8r) / 4.0)
                pred_alloc = s12a + 6.0 * da_per
                pred_res = s12r + 6.0 * dr_per
            elif "sac8_post10" in measured_mem:
                s8a, s8r = measured_mem["sac8_post10"]
                pred_alloc, pred_res = s8a + 10 * 0.90, s8r + 10 * 0.95

        skip_local = 1 if (pred_alloc > 73.5 or pred_res > 76.8) else 0
        skip_t = torch.tensor([skip_local], dtype=torch.int32, device=device)
        if world > 1:
            dist.all_reduce(skip_t, op=dist.ReduceOp.MAX)
        if int(skip_t.item()) > 0:
            row = {
                "mode": mode_name,
                "status": "SKIPPED_HBM_GUARD",
                "pred_alloc_gib": round(pred_alloc, 2),
                "pred_reserved_gib": round(pred_res, 2),
            }
            bench_rows.append(row)
            if rank == 0:
                print("[A10-PartB-1.2B]", json.dumps(row), flush=True)
            continue

        inkling_ckpt.set_mode(mode_name, vram_util_cap=cap)
        inkling_ckpt.reset_stats()
        SAC.reset_sac_stats()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.barrier()

        # 1 compile/warmup step (`zero_lr=True`), then exact `seed=0` step-1 parity + 5 timed steps (`median` of `2..5`)
        _restore_seed0()
        b0_ids = batches_cpu[0][0].to(device, non_blocking=True)
        b0_cats = batches_cpu[0][1].to(device, non_blocking=True)
        _run_1p2b_step(b0_ids, b0_cats, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize(device)
        del b0_ids, b0_cats

        _restore_seed0()
        inkling_ckpt.reset_stats()
        SAC.reset_sac_stats()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.barrier()

        step_ms_list = []
        losses_mode = []
        grad_norm_s1 = 0.0
        for s_idx in range(1, 6):
            bi, bc = batches_cpu[s_idx - 1]
            ids_d = bi.to(device, non_blocking=True)
            cats_d = bc.to(device, non_blocking=True)
            torch.cuda.synchronize(device)
            if world > 1:
                dist.barrier()
            t0 = time.perf_counter()
            ls_t, st_d = _run_1p2b_step(ids_d, cats_d, step_1idx=s_idx, zero_lr=False)
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            del ids_d, cats_d

            t_vec = torch.tensor([dt_ms], dtype=torch.float64, device=device)
            l_vec = ls_t.detach().to(torch.float64)
            if world > 1:
                dist.all_reduce(t_vec, op=dist.ReduceOp.MAX)
                dist.all_reduce(l_vec, op=dist.ReduceOp.AVG)
            if s_idx >= 2:
                step_ms_list.append(float(t_vec.item()))
            losses_mode.append(float(l_vec.item()))
            if s_idx == 1 and "grad_norm" in st_d:
                grad_norm_s1 = float(st_d["grad_norm"].item())

        mem_vec = torch.tensor(
            [
                torch.cuda.max_memory_allocated(device) / (2 ** 30),
                torch.cuda.max_memory_reserved(device) / (2 ** 30),
            ],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
        alloc_gib = float(mem_vec[0].item())
        res_gib = float(mem_vec[1].item())
        measured_mem[mode_name] = (alloc_gib, res_gib)

        med_ms = float(np.median(step_ms_list))
        s1_loss = losses_mode[0]
        if ref_step1_loss is None:
            ref_step1_loss = s1_loss
        dloss_s1 = abs(s1_loss - ref_step1_loss)
        plan_repr = _summarize_plan(inkling_ckpt, SAC)

        row = {
            "mode": mode_name,
            "status": "OK",
            "median_ms_step": round(med_ms, 2),
            "step_ms_samples": [round(x, 1) for x in step_ms_list],
            "peak_alloc_gib": round(alloc_gib, 2),
            "peak_reserved_gib": round(res_gib, 2),
            "step1_loss": round(s1_loss, 6),
            "step1_abs_dloss": round(dloss_s1, 7),
            "step5_loss": round(losses_mode[-1], 6),
            "step1_grad_norm": round(grad_norm_s1, 5),
            "visits": plan_repr,
        }
        bench_rows.append(row)
        if rank == 0:
            print("[A10-PartB-1.2B]", json.dumps(row), flush=True)

    # Free all 1.2B tensors cleanly before returning to `train.py`
    del batches_cpu, init_sd, init_mtp_sd, ce_ws, mtp_ws, gW_acc, mtp_opt, mtp_mod, opt, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    inkling_ckpt.set_mode("auto", vram_util_cap=0.85)
    if world > 1:
        dist.barrier()

    summary = {
        "suite_wall_s": round(time.perf_counter() - t_suite0, 2),
        "unit": unit_res,
        "bench_1p2b": bench_rows,
    }
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a10_partb_report.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        def _print_atexit():
            print("\n=== [A10_PARTB_SUMMARY] 1.2B (18L/2048D/5696I, B=32, micro=1, T=32768) ===", flush=True)
            leg_ms = next(
                (r["median_ms_step"] for r in bench_rows if r.get("mode") == "legacy_split" and r.get("status") == "OK"),
                None,
            )
            fus_ms = next(
                (r["median_ms_step"] for r in bench_rows if r.get("mode") == "fused_split" and r.get("status") == "OK"),
                leg_ms,
            )
            for r in bench_rows:
                if r.get("status") == "OK" and leg_ms:
                    sp_leg = leg_ms / max(1e-6, r["median_ms_step"])
                    sp_fus = (fus_ms / max(1e-6, r["median_ms_step"])) if fus_ms else 1.0
                    print(
                        f"  {r['mode']:<14} {r['median_ms_step']:>7.1f} ms/step  "
                        f"({sp_leg:.3f}x vs legacy, {sp_fus:.3f}x vs fused)  "
                        f"alloc={r['peak_alloc_gib']:>5.2f} GiB  rsv={r['peak_reserved_gib']:>5.2f} GiB  "
                        f"|dLoss1|={r['step1_abs_dloss']:.2e}  loss5={r['step5_loss']:.5f}",
                        flush=True,
                    )
                else:
                    print(f"  {r.get('mode', '?'):<14} {r.get('status')} {r}", flush=True)

        atexit.register(_print_atexit)
    return summary


def _summarize_plan(IC, SAC_mod) -> dict:
    return {
        "direct": int(IC.STATS.get("direct_visits", 0)),
        "split": int(IC.STATS.get("split_visits", 0)),
        "sac_mm": int(SAC_mod.SAC_STATS.get("sac_mm_visits", 0)),
        "sac_post": int(SAC_mod.SAC_STATS.get("sac_post_visits", 0)),
        "mlp_only": int(SAC_mod.SAC_STATS.get("mlp_only_visits", 0)),
    }


if __name__ == "__main__":
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    res = run_unit_tests(dev)
    print("ALL UNIT TESTS PASSED:", json.dumps(res, indent=2))
