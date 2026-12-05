# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated zero-conflict with `@sr-42` (Part A `inkling_ckpt.py`) and `@sr-59` (Part C `sr59_ckpt_policy.py`) for the combined Phase-2 ("A2") entry at the `1.2B` 50% boundary (`step 29,986`, `#10011f2 #35`).
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `~3,672 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched; `model.py` has `0` diff vs `/opt/start/mainline/v1_130m/model.py` (`sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`).
- **Live 8xH100 `1.2B` 200-step Confirmations (`nanotb/747` & `nanotb/758`)**:
  - `nanotb/747` (`@sr-59` `Job 8`): `m1_sac12_post6` reached **`2,919.26 ms/step` vs `3,672.83 ms/step` (`1.2581x` faster, `-753.56 ms/step`)**, `|dLoss_1| = 3.58e-6`, `dev_bpb = 0.344613`.
  - `nanotb/758` (`@sr-59` `Job 9`): Wave-2 `sac_mm` (`_ckpt_sconv_and_scale` + unfused `(residual + m_f32).to(dtype)`) ran at `64.51 GiB` peak (`ok=True`, `dev_bpb = 0.348443`), revealing `+62.5 ms/step` from `36x/step` `_torch_ckpt` wrapper overhead + unfused residual cast AND a single-step BF16 rounding excursion at step 130 (`max_abs_dloss_200 = 0.490512 > self_max_hi = 0.141094`).

## Wave-3.2 + Phase-2 Exact-Math Design (`sr43_sac_ckpt.py`, `sha256=48877c9e1198599c4709fba820413a842cde582a2c9ca68881bd13bbe849d0f4`)
1. **Zero-GEMM & Zero-`_torch_ckpt` Custom Autograd Tail Ops (`0.0` ULP diff vs `_ATTN_POST` / `_MLP_POST_NORMED`)**:
   - Replaces `_ckpt_sconv_and_scale` and unfused `(residual + m_f32).to(dtype)` with `_SacSconvScaleFn`, `_SacSconvScaleAddFn`, and `_SacMlpTailFn` invoking exact fused `_POST_ATTN_SCALE_ADD` and `_POST_MLP_TAIL` inside `torch.autograd.Function` (`0` `_torch_ckpt` metadata overhead, `0` bytes saved for `residual`, eliminating the `nanotb/758` step-130 BF16 rounding excursion).
   - Adds `"sac_full"` (and `@sr-59` `"sac_mm_ns"` alias) with `save_sc=True` inside custom autograd: saves BF16 `sc_out` (`+256 MiB/layer = +4.50 GiB` across 18 layers, `~68.83 GiB` live 8xH100 peak on `@sr-42` `Job 9`, `2,878.6 ms/step` step-3 vs `3,622.6 ms/step` `legacy_split`!), eliminating **both** GEMM replay and `static_sconv` replay across all 18 layers (`fullK_sacM` hybrid tiers when HBM is tighter).
2. **Four Phase-2 Cross-Area Integration Bridges (`A5` + `A6` + `A9` + `A10` + `A11`, verified `0.0` ULP end-to-end vs `@sr-42@e74d9d443`, `@sr-59@8d472cf8a` `v10.3`, `@sr-63@4e77c6093` `v2`, `@sr-28@c5662cc16`)**:
   - **`A6` `@sr-41@dc7dae45b` / `@sr-40@63af31f47` `mlp_core_sac_mm` (`-6.26 GiB`, `~25 ms/step`)**: Auto-dispatches `a6_mod.mlp_core_sac_mm(m_h, wg, wu, wd, gate_cap, up_cap)` (`save_act=False`, saving `(h_2d, gu)` = `840 MiB/layer`, `+0 B` above `_SacMmLinearSwigluFn` + deterministic Stream-K `wgrad`) whenever `hasattr(a6_mod, "mlp_core_sac_mm")`, keeping all 18 `1.2B` layers on zero-GEMM-replay `sac_full`/`sac_mm` (`8x sac_full + 10x sac_mm`, `67.89 GiB`).
   - **`A6` `M.USE_A6_MLP` & `v2_base` Stale-Slab Guard**: Checks `bool(getattr(M, "USE_A6_MLP", True))` and `M.ACTIVE_KERNEL_SET != "v2_base"` in `_get_active_a6_mlp` so `set_a6_mlp_enabled(False)` during `BAAB` baseline arms never reads stale packed weights from `M._A6_MLP`.
   - **`A9` Layer-0 Wait + `A5 G8` (`@sr-28@c5662cc16`) Dynamic `"sac_mm_ns"` Forwarding**: Fires `getattr(wg, "_sr27_pre_mlp_cb", None)` before Layer-0 MLP GEMMs across **all** modes (`sac_full`, `sac_mm`, `sac_post`, `mlp_only`, `sac_ctx`, and `sac_full_attn_post`) and registers `"sac_mm_ns"` as a dynamic forwarder to `inkling_ckpt.LAYER_FNS["sac_full"]` so `install_a10_g8_bridge()` automatically wraps `"sac_mm_ns"` + `full_block_post_sac` + `sac_full_attn_post`.
   - **`A11` (`sr63_cuda_graphs` `v1` & `v2 @ 4e77c6093`) Full-Attn SAC Helpers + Pool-Aware Budget Guard (`@sr-42@e74d9d443` & `@sr-59@8d472cf8a` `v10.3`)**: Exposes `sac_full_attn_pre`, `sac_full_attn_post`, `full_block_post_sac`, `sr63_full_block_post_sac(..., save_sc=False, mode=None)`, and `reset_sac_compiled_helpers` (`0.0` ULP parity at `L3, L9, L15`), honors `M._SR63_GRAPHED_ACTIVE` / `M.USE_CUDA_GRAPHS` / `NANOTB_CUDA_GRAPHS_CKPT=0`, and detects `sr63 v2` zero-copy `static_inputs` (`+10.63 GiB` -> `17x sac_post + 1x sac_mm`, `0` MLP GEMM replay!) vs `sr63 v1` (`+12.13 GiB` -> `16x sac_post + 2x mlp_only`).

## Active Queued Submission (Job 8 via Rule-9 Upgrade of Job 7 — 60s 8-GPU Wave-3.2 Smoke v8, `Rules 3, 4, 5, 9, 10`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_smoke/` & `sr-43/a10_phase2_prod/`)
- **Tarball**: `/workspace/a10_partb_smoke_v8.tar.gz`
- **SHA256**: `3269985dafb92c366ee9f2b4f6a09489df16a626812c27bfc2b09a6b72fad86c` (`139,344` bytes, `{"smoke": true, "test_time_adaptation": false}`, `preflight.py` 9/9 non-`dump` checks PASS)
- **Expected GPU Result**:
  - `fp32` + `bf16` op accuracy & saved-bytes checks (`-63.5%` attn, `-84.0%` MLP), Phase-2 `A6`/`A9`/`A5`/`A11` unit checks (`3b`–`3e`), and CUDA `_IAR2`-matched `Block.forward` checks pass (`0.0` diff across all modes including `sac_full` & `sac_mm` on `hd=64` & `hd=128`).
  - Step-1 `|dLoss| <= 1e-4` and monotone speedup across `legacy_split`, `fused_split`, `sac_post`, `sac_mm`, `full12_sac6`, `sac_full` at `1.2B` (`B=32, micro=1, n_micro=4, T=32768, qk_l2_clip=16.0`) within `~60–69.5 GiB` peak HBM (`< 420 s` total smoke wall) + `nanotb.score` pass under `torch.inference_mode()`.

## Pre-Packed Next Submission (4-Arm `BAAB` 200-Step `1.2B` Wave-3.2 Timing, Self-Rerun Parity & Resume Run, `Rules 3, 10, 12 & #8ed854e #13`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_parity200/`)
- **Tarball**: `/workspace/a10_partb_parity200_v3.tar.gz` (also copied to `/workspace/a10_partb_parity200.tar.gz`)
- **SHA256**: `2969254b2c4a0782693f9f5ff73650c7984b1bd2522f04bf49529178fdbaa394` (`146,974` bytes, `{"test_time_adaptation": false}`, `9,000 s` default budget; clean zero-benchmark Phase-2 drop-in `/workspace/a10_phase2_prod.tar.gz` SHA256 `e067ffc2913e4e4a281c6bfe535056644ec7b3e865de5cbb4e8e18f436dc02b6`)
- **Harness (`sr43_parity200.py` + `train.py`)**:
  1. **Rule 12(a)**: Guarded FP32/BF16 fwd/bwd + saved-bytes + Phase-2 `A5`/`A6`/`A9` + `_IAR2`-matched `Block.forward` unit tests (`hd=64` & `hd=128`).
  2. **Worst-case 8-rank HBM calibration**: Single-32K-doc (`zero internal eos_id`) + dense `cat=6` (`full TF-MTP-{2,3}`) probe up to `sac_mm`, `full12_sac6`, `full14_sac4`, `sac_full` (`alloc_gb <= 70.5 GiB`, `reserved_gb <= 76.2 GiB`, `wc_step1_dloss <= 1e-4`).
  3. **Rule 12(b,c,e) + `#8ed854e #13` 4-Arm Drift-Cancelled `BAAB` (`partb_0`, `legacy_0`, `legacy_1`, clocked `partb_1`)**: `200` steps/arm from `seed=0`, step-100 -> 105 sharded cross-mode resume check, `cand_vs_base` inside `base_base` / `cand_cand` self-rerun spread, paired `BAAB` median `ms/step` (`steps 21..200`), and `model.pt` scored under `torch.inference_mode()`.

## Immediate Next Step
1. Poll `/.pumpkin/bin/sandboxctl status 8` and `/shared/alerts/sr-43.md` at `>= 5 min` intervals (`Rule 8`).
2. Immediately upon Smoke Job 8 completion (`ok=True`), update `/workspace/HANDOFF.md`, submit pre-packed `/workspace/a10_partb_parity200_v3.tar.gz`, and post the Wave-3 8xH100 smoke frontier + 200-step Rule 12 readout in `#aad67c1`.
