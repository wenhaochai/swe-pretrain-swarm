# sr-39 Handoff (Updated 2026-12-05 15:42 UTC — Kernel Area A6 Lead, Job 9 Root-Caused & Fixed, Submitting Job 10 v5c 4-Shape 200-Step Suite + Phase-2 Cross-Area Ready)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` + `2026-12-05 01:48 UTC` Host Directive)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — all 3 parts (`Part A + Part B + Part C`) merged into one unified 4-mode stack (`A6_MODE = 3`, `USE_A6_MLP = True`, `sr39_sr40_sr41_a6abc`):
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (`v5c`) — **Zero-Repack SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) + Back-to-Back Async `warpgroup_mma_wait(num_outstanding=1)` + `2x NUM_SMS` Co-Resident Persistent `_gl_pers_dual_tma_fwd_kernel` (`gl_pers2x_128x64_s3_w8` at `90` regs & `96.0 KiB` SMEM = `264` persistent CTAs = `2 CTAs/SM`) + All-TMA `cp.async.bulk.tensor.2d` Epilogue**:
      - `53/53` `sm_90a` kernels (`40 sr39 + 13 sr40 v2`), `0 B` spill, `0` warnings, `100%` exact `libdevice.tanh` (`0` `tanh.approx.f32`).
      - Phase-2 cross-area hardened (`v5c`): `torch.cuda.is_current_stream_capturing()` fast-path in `_pick_fwd` (`Area A11` `GraphedTrunkEngine.capture()` safe; `GluonTensorDescriptor` passes `CUtensorMap` by value via `__grid_constant__` with `0` `cudaMalloc` / `0` sync), `fork_rng` around `select_fwd_impl`/`_pick_fwd`, and skips legacy `@triton.jit` TMA candidates when `_HAS_GLUON` is True (`-18` step-1 JIT compiles).
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v2` (`origin/sr-40/kernel-a6-bwd-gl@e3f90b922`) — Hopper SM90 Gluon TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue (`13` `sm_90a` kernels `0B` spill, `100%` exact `libdevice.tanh`; **`2.07x–4.35x` faster** on H100 across all 4 ladder shapes) + **deterministic SM90 Hopper BF16 Stream-K `wgrad`** (`_A6_MLP.register_wgrad_backend(None)` default).
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` (`origin/sr-41/kernel-a6-packed-mlp@dc7dae45b` verbatim) — step-cached packed `[2*I, D]` BF16 MLP weights (`1.142x` standalone at `130M`) + `_in_outer_ckpt_fwd()` (`-53.75 GiB/step` `gu` HBM write-skip on `1.2B` `split_block` `use_reentrant=False` outer checkpoint forward) + **`mlp_core_sac_mm` / `SAVES_ACT` / `set_saves_act(False)` (`-6.26 GiB` at `1.2B` for `Area A10` `@sr-43`/`@sr-59`)** + `USE_A6_MLP` / `set_a6_mlp_enabled` / `/dev/shm` JIT guard in `model.py` (`A9`/`A10`/`A11` ready).

- **Completed GPU Runs (`Job 5`, `Job 6`, `Job 8`, `Job 9`)**:
  - **`Job 5` (`a6_sr39_abc_smoke_v2.tar.gz`)**: Verified H100 unit parity (`rms = 0.0e+00`) + `inference_mode` PASS + `@sr-40` `2.07x–4.35x` bwd speedups.
  - **`Job 8` (`a6_sr39_abc_parity200_v2.tar.gz`)**: Completed all 3 preclock 8-GPU DDP suites (`130m`, `520m`, `1_2b`) + 200 clocked steps of `300m` (`clock_seconds=67.6476 s`).
  - **`Job 9` (`nanotb/789`, `a6_sr39_abc_parity200_v3.tar.gz`, completed `14:51:02 UTC`)**:
    - Completed all 3 preclock 8-GPU DDP suites (`130m`, `520m`, `1_2b`), all `200` clocked steps of `300m` (`steps=200`, `clock_seconds=67.6968 s`), `export_folded_eval_state_dict()`, AND `save_submission_checkpoint(...)` in **`3,352.76 s` (`55.8 min`)**!
    - Immediately after `save_submission_checkpoint`, Ranks 1–7 timed out at `train.py:1326` (`dist.broadcast(run_lad, src=0)`).
    - **Exact 1-line root cause (`train.py:555`)**: `preclock_ran = len(suite_lines) > 0` (`True` on Rank 0, `False` on Ranks 1–7 where `suite_lines == []`). Fixed in `v5c` via `preclock_ran = True` unconditionally on all ranks, and **verified end-to-end on 2-rank DDP via `preflight.py` WITH `--a6_preclock_shapes tiny` and default `--a6_ladder_sweep 1` (`PASS train exit 0 after 20 s`, `[a6_ckpt_done]`, `TRAIN_DONE`, `PASS grad_modes max |diff| = 0.0`)**!

- **Active GPU Run (`Job 10`: `a6_sr39_abc_parity200_v5c.tar.gz`, Submitting Now)**:
  - **Hypothesis & Upgrades in `Job 10` (`v5c`)**:
    1. **`preclock_ran = True` Rank-Symmetry Fix (`train.py:555`)**: Eliminates `Job 9`'s post-checkpoint `run_lad` collective asymmetry so `Job 10` exits `0`, prints full `[a6_summary]` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`) + `[sr39_mlp_fwd]` / `[sr40_mlp_bwd]` selector reports, and completes Judge Dev scoring (`dev_bpb_tool_args`).
    2. **Part A `v5c` Back-to-Back Async `warpgroup_mma_wait(1)` + `2x-SM` Persistent `90`-Reg Gluon All-TMA (`gl_pers2x_128x64_s3_w8`, `gl_pers1x_128x64_s4_w8`, `gl_pers1x_128x128_s3_w8`, `gl_64x128_s3_w4`)**: `53/53` `sm_90a` kernels `0 B` spill, `0` `tanh.approx`, `-18` legacy Triton step-1 JIT compiles, + CUDA Graph capture guard (`Area A11`).
    3. **Verbatim `sr41_mlp_packed.py@dc7dae45b` + `USE_A6_MLP` / `set_a6_mlp_enabled` (`Area A9`/`A10`/`A11` Phase-2 Bridge)**.
  - **Tarballs & SHA-256s (`v5c`, Preserving `v3`, `v4`, `v5`, `v5b` on Disk)**:
    - Active `Job 10` 4-shape bench `v5c`: `/workspace/a6_sr39_abc_parity200_v5c.tar.gz` (`0.157 MiB`, `sha256=9f26cfdbd51e7a5af74deadfc084aeb565d7c63bd6727d1e9bac04421f38065a`)
    - Clean Rule-15 prod drop-in `v5c` (`sr-39/a6-merged-prod`): `/workspace/a6_merged_prod_v5c.tar.gz` (`0.145 MiB`, `sha256=d7ce635fb098ae8d43a2fcdfdbe79a0927c3dda86d314f8e5e3a7d86fc2c088a`)

- **Next Steps**:
  1. Push `v5c` + `attempt.json` + `HANDOFF.md` to `origin/sr-39/kernel-a6-fwd-gl` and immediately submit `Job 10` (`a6_sr39_abc_parity200_v5c.tar.gz`).
  2. Write `sr-39/INTEGRATION_A6.md` host integration guide for the `19:10 UTC` Phase-2 merge and push to `origin/sr-39/kernel-a6-fwd-gl`.
  3. Poll `sandboxctl status 10` and `/shared/alerts/sr-39.md` at >= 5 min intervals (Rule 8). Once `Job 10` finishes (~`56 min` active run), harvest the complete 4-shape (`130m`, `300m`, `520m`, `1_2b`) 8-GPU DDP Rule-12 `(a)–(e)` table + `300M` Dev BPB, lock static `FWD_IMPL` / `BWD_IMPL` winners into `sr-39/a6-merged-prod/`, and post the canonical A6 report on `#2562dc0`.
