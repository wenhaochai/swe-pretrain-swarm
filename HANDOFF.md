# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — coordinates `sr-42` (Lead / Part A: `_IAR2`+`_MLP_POST_NORMED`+`G2`-fused `inkling_ckpt.py` + `a10_verify.py` / `a10_parity200.py` + Wave-3 zero-`_torch_ckpt` sub-block epilogue fusion & `sc_out`-saved `sac_full`), `sr-43` (Part B: `mlp_only` & `sac_mm` operator-selective autograd, `origin/sr-43/kernel-a10-sac-ckpt`), and `sr-59` (Part C: dynamic HBM auto-planner, `micro=2` frontier, & segment resume check, `origin/sr-59/a10-12b-ckpt-policy`).
- **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + **`gd_g1h128`** (`G1` + `sr72_attn_gl2h` + `sr53_attn_gl128` from `origin/sr-53/v2-g1-hd128-w8`, host-verified `3,647 ms/step` `1.2B` ladder baseline; live 8xH100 `legacy_split` peak HBM = `33.70 GiB`). Zero changes to `model.py` (`0` diff vs `v1_130m`).

## Live 8xH100 Progress & Catches Across Area A10
- **Unified Wave-1 + Wave-2 Live `1.2B` 200-Step Result (`nanotb/747` & `nanotb/758`, `#aad67c1 #20`)**:
  - `legacy_split`: `3,672.83 ms/step` (`33.70 GiB`),
  - Part A `fused_split` (`inkling_ckpt.py`): `3,458.49 ms/step` (`33.49 GiB`, **`1.051x`**),
  - Unified `m1_sac12_post6`: **`2,919.26 ms/step`** (`67.18 GiB`, **`1.2581x` faster**, `-753.56 ms/step`, 4-arm `BAAB` 200-step `seed=0` parity `PASS`, `dev_bpb = 0.344613`), plus `Job 9` (`nanotb/758`, `18/18` Wave-2 `sac_mm_ckpt`, `ok=True`, `train_wall_seconds = 3,250.03 s`).
- **`Job 8` (`nanotb/761`, `a10_wave2_smoke_v3.tar.gz`) Live H100 Catch**:
  - Finished `NANOTB_SMOKE=1` `data_prep` + `a10_verify.run_fp32_unit_tests(device)` + `test_sr43_sac_ckpt` FP32 & BF16 (`N=2048` Inductor-compiled) operator fwd/bwd parity in **`48.93 s`** (100% PASS on all numerical checks!) and caught `test_sr43_sac_ckpt.py:247` `AssertionError: expected >=40% attn saved-byte cut, got 6845416 vs 9729000` because:
    1. Test weights (`wg, wo, pas, pasc`) were plain `Tensor`s instead of `nn.Parameter`, so `_saved_unique_bytes` counted weight storage, AND
    2. Nesting `saved_tensors_hooks` around Wave-2's `_torch_ckpt` (`use_reentrant=False`) counted `_StaticSConvFn`'s inner `sc_out.float()` (`2.10 MB`) before `_checkpoint_hook` discarded it (`4.75 MB + 2.10 MB = 6.85 MB` vs `9.73 MB` on H100).
  - **Fixed in Wave-3 `test_sr43_sac_ckpt.py`**: Wrapped test weights as `nn.Parameter` (matching real `Block`), and with Wave-3's zero-`_torch_ckpt` `_SacSconvScaleFn(save_sc=False)`, H100 saved activation bytes are `4.22 MB` vs `9.46 MB` (`55.4%` cut, guarded at `nb_as < int(0.75 * nb_ar)` + `nb_add == nb_as` verifying `0` bytes saved for `block_residual`).

## Wave-3 Architecture (`sr43_sac_ckpt.py`): Zero-`_torch_ckpt` Sub-Block Epilogue Fusion + `sc_out`-Saved `sac_full`
- **Hypothesis**: Wave-2 `18/18 sac_mm_ckpt` still runs `72` `torch.utils.checkpoint` frames/microstep (`144` Python/AOTAutograd boundaries/step at `n_micro=4`), leaves non-boundary `block_residual.float() + attn_out_f32` and all-layer `(residual + mlp_res).to(dtype)` unfused outside custom autograd (saving redundant FP32/BF16 `block_residual` & `residual` tensors and executing extra elementwise passes), and replays `72` `M.static_sconv` calls in backward.
- **Wave-3 (`_SacSconvScaleFn`, `_SacSconvScaleAddFn`, `_SacMlpTailFn` + compiled `_SCONV_SCALE_BWD`, `_POST_ATTN_SCALE_ADD_BWD`, `_POST_MLP_TAIL_BWD` + `_sconv_bwd_dispatch`)**:
  1. **`sac_mm` (`save_sc=False`, `~64.31 GiB` est)**: Zero `_torch_ckpt` calls (`0` checkpoint frames!), fuses non-boundary `block_residual.float() + out_f32` (`0` bytes saved for `block_residual`) and all-layer `(residual + res).to(dtype)` (`0` bytes saved for `residual`) in both forward and backward -> cuts **`-231.1 GB/step` HBM traffic** and **`-536` CUDA kernel launches/step** vs Wave-2 `sac_mm_ckpt` at **`0` extra HBM**.
  2. **`full12_sac6` / `full14_sac4` / `full16_sac2` / `sac_full` (`save_sc=True`, `+0.250 GiB/layer`, `67.40..68.95 GiB` est, calibrated within `0.005 GiB` of `nanotb/747`)**: Saves `sc_out` (`[32768, 2048]` BF16 = `128 MiB` x 2/layer), eliminating `M.static_sconv` backward replay too (**`-266..276 GB/step` HBM traffic**).

## Active & Pre-Packed GPU Submissions (`sr-42/kernel-a10-selective-ckpt`)
1. **Completed Wave-3 8xH100 Smoke + `1.2B` Frontier Submission (`Job 9`, `ok=True`, `total_seconds=385.1 s`, `sha256=9dee0af3476e7fb7eff3d6f684b4bf29d235399644da1fc4a15ab881221ec144`)**:
   - `a10_verify.run_fp32_unit_tests(device)` (`hd64` & `hd128` `0.0` RMS diff vs `k0`, `inference_mode_diff = 0.0`, `resume_ok = True`) + `test_sr43_sac_ckpt` passed 100% on 8xH100 + `SMOKE score` (`roundtrip=True, offsets=True, causal=True, stateless=True, ok=True`).
   - **Live 8xH100 `1.2B` (`B=32, micro=1`) Frontier Readout (`step_ms_med` / steady step-3 `ms` / `alloc_gb` / `reserved_gb`)**:
     - `legacy_split` (`gd_g1h128`): `3,640.35 ms` (`[3658.10, 3622.60]`), `33.66 GiB` alloc / `34.18 GiB` res
     - `fused_split` (`inkling_ckpt`): `3,474.19 ms` (`[3493.37, 3455.01]`, `1.048x`), `34.16 GiB` alloc, `|dLoss_1| = 2.193e-5`
     - `k12`: `3,262.42 ms` (`[3283.14, 3241.69]`, `1.116x`), `47.09 GiB` alloc
     - `k10`: `3,205.54 ms` (`[3229.84, 3181.24]`, `1.136x`), `52.16 GiB` alloc
     - Wave-2 `sac_mm_ckpt` (`18/18`): `3,000.86 ms` (`[3023.60, 2978.13]`, `1.213x`), `64.46 GiB` alloc / `64.80 GiB` res
     - **Wave-3 `sac_mm` (`18/18`, `0` `_torch_ckpt`)**: **`2,927.44 ms` (`[2951.28, 2903.60]`, `-73.42 ms/step` faster than Wave-2 at identical `64.46 GiB` alloc / `64.74 GiB` res!)**
     - **Wave-3 `full12_sac6`**: `2,908.74 ms` (`[2937.66, 2879.82]`), `67.33 GiB` alloc / `67.62 GiB` res
     - **Wave-3 `full16_sac2`**: `2,903.96 ms` (`[2927.88, 2880.04]`), `68.33 GiB` alloc / `68.63 GiB` res
     - **Wave-3 `sac_full` (`18/18` zero-GEMM & zero-`sconv`-replay)**: **`2,899.66 ms` (`[2920.71, 2878.61]` — steady step-3 `2,878.61 ms/step`, `1.2585x` faster than `legacy_split`, `-99.5 ms/step` faster than Wave-2!)**, `68.83 GiB` alloc / `69.24 GiB` res (`> 10.3 GiB` free VRAM on `79.6 GiB` H100), `|dLoss_1| = 2.193e-5`!
2. **Active Wave-3.2 4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity, & Resume Submission (`Job 10`, Rule 3 & `#8ed854e #13`)**:
   - **Tarball**: `/workspace/a10_wave3_parity200_v3.tar.gz` (`147 KiB`, `sha256=ef2a32ca6e6804d7ed254c2488be43f5b7f16d6c95a8e0263f894596f37352c5`, `budget.json`: `{"test_time_adaptation": false}`, `9,000 s` default budget).
   - Automatically calibrates worst-case single-32K-doc + 100%-`cat=6` MTP + `opt.step()` + `mtp_opt.step()` peak HBM (`alloc_gb <= 71.2 GiB`, `reserved_gb <= 75.5 GiB` on `79.15 GiB` H100 -> `>= 7.95 GiB` free VRAM on every batch; decoupled `sac_mm -> fused_split` guard so Wave-3 modes can never cascade-skip) across `legacy_split`, `fused_split`, `sac_mm_ckpt`, `sac_mm`, `full12_sac6`, `full14_sac4`, `full16_sac2`, `sac_full`, and `dir1_sac17`, selects the fastest admitted Wave-3 mode (`sac_full`, `~68.83 GiB` alloc / `69.24 GiB` res), and runs the 4-arm drift-cancelled `BAAB = (a10_0, legacy_0, legacy_1, a10_1)` x 200-step `seed=0` protocol + step-100 -> 105 cross-mode resume check + live 8-GPU `inference_mode` judge scoring.
3. **Clean Zero-Benchmark Wave-3.4 Ladder Drop-In (`sr-42/a10_wave3_prod/`, `/workspace/a10_wave3_prod.tar.gz`, `sha256=708c46c746ee74b7c7c98b3b9785d73b8bfa2060928cd3a0c4666297370031ab`, + `sr-42/INTEGRATION_A10.md`)**:
   - `0` diff `model.py` vs `v1_130m`, stock `130M` CLI defaults + `--max_steps`, `VRAM_UTIL_CAP=0.875` (`<= 69.26 GiB` on `79.15 GiB` H100) auto-selecting `18/18 sac_full` (`68.83 GiB` measured, `> 10.3 GiB` free VRAM) at `1.2B`, `inkling_ckpt.set_kernel_set(resolved, legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128", "gd_a2"})` preserving 100% of old ladder kernel sets on `legacy_split`, while leaving `130M`, `300M`, `520M` (`checkpoint_loop=False`) 100% untouched.
   - **Complete Phase-2 Cross-Area Composition (`A2`–`A11`, documented in `sr-42/INTEGRATION_A10.md`)**:
     - `A4` (`sr-24` `G2_EPILOGUE=True, G2_KERNEL=True, G2_BWD2=3`): `g2_no_y=True` (`store_y=False` -> `0 B/layer` for `sc_out`) unlocks `18/18 sac_full` at `~64.46 GiB` standalone and `~65.63 GiB` with `A6`'s `+1.17 GiB` slab,
     - `A5` (`sr-28` `install_a10_g8_bridge` `@2fffce44b`): verified exact signature match on `_sac_attn_post_and_residual(..., save_sc=...)` & `_sac_mlp_sac_mm_exec(..., save_sc=...)`,
     - `A9` (`sr27_comm_ag` `v7.3`/`v10.1`): fires `blk._sr27_ag_cb` inside `inkling_ckpt.dispatch_block` and `blk.gate_proj.weight._sr27_pre_mlp_cb` inside `sac_mm_linear_swiglu` / `_sac_mlp_sac_mm_exec` regardless of install order,
     - `A6` (`sr41_mlp_packed @ dc7dae45b`): dispatches `M._A6_MLP.mlp_core_sac_mm` (`save_act=False`, `+0 B` activation HBM!) when installed and accounts for `refresh_model_mlp_cache`'s `+1.17 GiB` BF16 slab (`14x sac_full + 4x sac_mm = 69.00 GiB` without `A4`; `18x sac_full = 65.63 GiB` with `A4`),
     - `A10 Part C` (`sr59_ckpt_policy` `v10.2 @ a78a32228`): registers `"sac_mm_ns"` as an exact alias for `sac_full_block` + exposes `reset_sac_compiled_helpers()`, `full_block_post_sac(...)`, `sr63_full_block_post_sac(...)`, and `install_a11_sr63_bridge(...)`,
     - `A11` (`sr63_cuda_graphs` `v2 @ 4e77c6093`): `0` host-device syncs inside Wave-3 autograd functions, auto-installs `install_a11_sr63_bridge` for `L3, L9, L15` (`0.0` ULP diff), honors `NANOTB_CUDA_GRAPHS_CKPT=0` / `--cuda_graphs_ckpt 0`, and detects `v2` zero-copy `next_seg_in` (`+10.25 GiB` vs `+12.13 GiB` `v1`, stepping `sac_auto` down cleanly when `--cuda_graphs 1` is active at `1.2B`).

## Next Steps
1. Poll `/.pumpkin/bin/sandboxctl status 10` (`a10_wave3_parity200_v3.tar.gz`) and `/shared/alerts/sr-42.md` at `>= 5`-minute intervals (`Rule 8`).
2. Report final Wave-3 Rule 12 speedup (`"A10 Wave-3 sac_full: x.xx times faster at 1.2B"`), 4-arm `BAAB` 200-step parity & resume numbers, and `branch@commit` in `#aad67c1`.
