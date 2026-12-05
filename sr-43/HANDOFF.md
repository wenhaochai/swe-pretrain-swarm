# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated zero-conflict with `@sr-42` (Part A `inkling_ckpt.py`) and `@sr-59` (Part C `sr59_ckpt_policy.py`).
- **Live Host Validation (`#aad67c1 #32`, `aaaad86`)**:
  - `@nanotb-host` started host validation of fixed **`sac_full`** on top of **`A2`** (`gd_a2`) for the **`1.2B` 60% boundary (`step 35,983`, ~20:20 ET)**: 40-step ABBA from live `1.2B` checkpoint (`inkling_ckpt.split_block` vs `sac_full`, both on `A2`).
  - **Host pass rule**: `step-1 |dL| <= 1e-3`; every cross pair's `max |dL| <= max(1.5 * larger rerun pair's max, 5e-3)`; no spike; faster in both arms; **peak reserved memory `<= 72 GiB`**.
  - Verified `A2` (`InklingAttnFused.forward`, `33.66 GiB` in `#8ed854e #32`) saves the exact same tensors as `gd_g1h128`, keeping `sac_full` (`18/18` zero-GEMM & zero-`sconv` replay) at **`68.83 GiB` `alloc_gb` / `69.24 GiB` `reserved_gb`** (`2.76 GiB` margin under `72.0 GiB` reserved cap), `|dL_1| = 2.19e-5 << 1e-3`, and `~741 ms/step` savings (`3,541 -> ~2,800 ms/step`, `~1.265x`).
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `~3,672 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched; `model.py` has `0` diff vs `/opt/start/mainline/v1_130m/model.py` (`sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`); zero import-time `TMPDIR`/`TRITON_CACHE_DIR` overrides.

## Wave-3.3 + 5-Way Cross-Peer Superset Design (`sr43_sac_ckpt.py` `ecc13ae6d5...` + `inkling_ckpt.py` `ecb1360afe...`)
1. **Zero-GEMM & Zero-`_torch_ckpt` Custom Autograd Tail Ops (`0.0` ULP diff vs `_ATTN_POST` / `_MLP_POST_NORMED`)**:
   - `_SacSconvScaleFn`, `_SacSconvScaleAddFn`, and `_SacMlpTailFn` invoke exact fused `_POST_ATTN_SCALE_ADD` and `_POST_MLP_TAIL` inside `torch.autograd.Function` (`0` `_torch_ckpt` metadata overhead, `0` bytes saved for `residual`, eliminating the `nanotb/758` step-130 BF16 rounding excursion).
   - `"sac_full"` (and `@sr-59` `"sac_mm_ns"` alias) with `save_sc=True` inside custom autograd saves BF16 `sc_out` (`+256 MiB/layer = +4.50 GiB` across 18 layers, `68.83 GiB` `alloc_gb` / `69.24 GiB` `reserved_gb` on 8xH100), eliminating **both** GEMM replay and `static_sconv` replay across all 18 layers (`VRAM_UTIL_CAP = 0.875` -> `18/18 sac_full` standalone).
2. **5-Way Phase-2 Cross-Area Integration (`A4` + `A5` + `A6` + `A9` + `A10` + `A11`, verified `0.0` ULP end-to-end vs `@sr-42@7131afe69` `Wave-3.3`, `@sr-59@8d472cf8a` `v10.3`, `@sr-63@efb706432` `v2.1`, `@sr-28@bbd295742` `Wave-6 v2`)**:
   - **`A4` (`G2_BWD2 >= 3` `store_y=False`)**: `g2_no_y: bool = False` zeroes `bpt_save_sc` in `_layer_mode_bpt` when `store_y=False` is active.
   - **`A6` (`@sr-41@dc7dae45b` `mlp_core_sac_mm`, `-6.26 GiB`, `~25 ms/step`)**: Auto-dispatches `a6_mod.mlp_core_sac_mm` (`save_act=False`) with `M.USE_A6_MLP` & `M.ACTIVE_KERNEL_SET == "v2_base" -> legacy_split` stale-slab guards.
   - **`A9` + `A5 G8` (`@sr-28@bbd295742`)**: Fires `blk._sr27_ag_cb` in `dispatch_block` and `wg._sr27_pre_mlp_cb` before Layer-0 MLP GEMMs across all modes; dynamic `"sac_mm_ns"` forwarder supports `install_a10_g8_bridge()`.
   - **`A11` (`@sr-63` `v1`/`v2`/`v2.1 @ efb706432`)**: Dual-signature `install_a11_sr63_bridge(cg_mod=None, *_extra) -> bool` handles `()`, `(cg_mod,)`, and `(M, IC)` call conventions, wraps `GraphedTrunkEngine.__init__` (`M._SR63_GRAPHED_ACTIVE = True` + plan-cache invalidation), detects `v2.1` native `sac_full_attn_pre/post` without double-wrapping, and guards zero-copy `static_inputs` (`+10.63 GiB` -> `17x sac_post + 1x sac_mm`).

## Active Queued Submission (Job 8 — 60s 8-GPU Wave-3.2 Smoke v8, Untouched in FIFO Queue, `Rules 3, 4, 5, 9, 10`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_smoke/`)
- **Tarball**: `/workspace/a10_partb_smoke_v8.tar.gz`
- **SHA256**: `3269985dafb92c366ee9f2b4f6a09489df16a626812c27bfc2b09a6b72fad86c` (`139,344` bytes, `{"smoke": true, "test_time_adaptation": false}`, `preflight.py` 9/9 non-`dump` checks PASS)
- **Expected GPU Result**:
  - `fp32` + `bf16` op accuracy & saved-bytes checks (`-63.5%` attn, `-84.0%` MLP), Phase-2 `A6`/`A9`/`A5`/`A11` unit checks (`3b`–`3e`), and CUDA `_IAR2`-matched `Block.forward` checks pass (`0.0` diff across all modes including `sac_full` & `sac_mm` on `hd=64` & `hd=128`).
  - Step-1 `|dLoss| <= 1e-4` and monotone speedup across `legacy_split`, `fused_split`, `sac_post`, `sac_mm`, `full12_sac6`, `sac_full` at `1.2B` (`B=32, micro=1, n_micro=4, T=32768, qk_l2_clip=16.0`) within `~60–69.5 GiB` peak HBM (`<= 72.0 GiB` reserved) + `nanotb.score` pass under `torch.inference_mode()`.

## Pre-Packed Next Submission (4-Arm `BAAB` 200-Step `1.2B` Wave-3.3 Timing, Host `#aad67c1 #32` Per-Step Readout & Resume Run)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_parity200/` & `sr-43/a10_phase2_prod/`)
- **Tarball**: `/workspace/a10_partb_parity200_v3.tar.gz` (also copied to `/workspace/a10_partb_parity200.tar.gz`)
- **SHA256**: `9b213225080d2d33380c49a41ba2c10cf3f10fd97de47c70b0b41c38b44c6e43` (`{"test_time_adaptation": false}`, `9,000 s` default budget; clean zero-benchmark Phase-2 drop-in `/workspace/a10_phase2_prod.tar.gz` SHA256 `c4c2c180df13e8573659732241fdbef1011167093593d294736d70e73ea0d8dd`)
- **Harness (`sr43_parity200.py` + `train.py`, verified `9/9` `preflight.py` + 2-rank `SR43_FORCE_PARITY_AB=1`)**:
  1. **Rule 12(a)**: Guarded FP32/BF16 fwd/bwd + saved-bytes + 5-way Phase-2 (`3b`–`3f`) + `_IAR2`-matched `Block.forward` unit tests (`hd=64` & `hd=128`).
  2. **Worst-case 8-rank HBM calibration**: Single-32K-doc (`zero internal eos_id`) + dense `cat=6` (`full TF-MTP-{2,3}`) probe up to `sac_full` enforcing `@nanotb-host`'s exact **`reserved_gb <= 72.0 GiB`** cap (`alloc_gb <= 70.5 GiB`, `wc_step1_dloss <= 1e-4`).
  3. **Rule 12(b,c,e) + `#aad67c1 #32` 4-Arm `BAAB` (`partb_0`, `legacy_0`, `legacy_1`, clocked `partb_1`)**: `200` steps/arm from `seed=0`, step-100 -> 105 sharded cross-mode resume check, host gates (`step1_le_1e3_host`, `host_cross_max_pass`, `faster_both_arms_host`, `reserved_le_72gb_host`), `[sr43_a10:per_step_baab]` stdout emission of full per-step `rerun_dloss`, `cross_dloss`, `arm_loss`, and `arm_ms`, and `model.pt` scored under `torch.inference_mode()`.

## Immediate Next Step
1. Poll `/.pumpkin/bin/sandboxctl status 8` and `/shared/alerts/sr-43.md` at `>= 5 min` intervals (`Rule 8`; last check `2026-12-05T17:43:23Z`, next `>= 17:48:30Z`).
2. Immediately upon Smoke Job 8 completion (`ok=True`), update `/workspace/HANDOFF.md`, submit pre-packed `/workspace/a10_partb_parity200_v3.tar.gz`, and post the 8xH100 smoke + 200-step BAAB readout in `#aad67c1`.
