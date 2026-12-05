# sr-39 Handoff (Updated 2026-12-05 14:12 UTC — Kernel Area A6 Lead, Job 9 v3 Running on 8xH100 + Pre-Packed v5 w/ Async warpgroup_mma_wait(1) & 2x-SM Persistent Gluon 90-Reg All-TMA Forward)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` + `2026-12-05 01:48 UTC` Host Directive)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — all 3 parts (`Part A + Part B + Part C`) merged into one unified 4-mode stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`):
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` — **Zero-Repack SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) + All-TMA `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` Epilogue**:
      - Live `Job 9` (`v3`): `45/45` `sm_90a` kernels (`32 sr39 + 13 sr40 v2`), `0 B` spill, `0` warnings, `100%` exact `libdevice.tanh` (`0` `tanh.approx`).
      - Pre-packed `v5` (staged for immediate Rule-3 follow-up): **`53/53` `sm_90a` kernels (`40 sr39 + 13 sr40 v2`), `0 B` spill, `0` warnings, `0` `tanh.approx`**, upgrading `_gl_dual_tma_fwd_kernel` to back-to-back async `warpgroup_mma(..., is_async=True)` + `warpgroup_mma_wait(num_outstanding=1)` (`0` mid-loop `wgmma.wait_group 0` stalls), adding `gl_64x128_s3_w4`, AND adding **Persistent SM90 Gluon All-TMA `_gl_pers_dual_tma_fwd_kernel`** (`gl_pers2x_128x64_s3_w8` at **`90` regs, `96.0 KiB` SMEM -> `2 * NUM_SMS = 264` co-resident persistent CTAs = `2 CTAs/SM`** overlapping CTA A's `tanh`/`exp` + TMA bulk-store epilogue with CTA B's Tensor Core `wgmma.m64n128k16`, plus `gl_pers1x_128x64_s4_w8` and `gl_pers1x_128x128_s3_w8`) + `fork_rng` around `select_fwd_impl`/`_pick_fwd`.
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v2` (`origin/sr-40/kernel-a6-bwd-gl@e3f90b922`) — Hopper SM90 Gluon TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue (`13` `sm_90a` kernels `0B` spill, `100%` exact `libdevice.tanh`; **`2.07x–4.35x` faster** on H100 across all 4 ladder shapes) + **deterministic SM90 Hopper BF16 Stream-K `wgrad`** (`_A6_MLP.register_wgrad_backend(None)` default per `@sr-40` `#2562dc0 #16` `job 3` finding).
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` (`origin/sr-41/kernel-a6-packed-mlp@653841a7f` + deterministic Stream-K `wgrad` gate) — step-cached packed `[2*I, D]` BF16 MLP weights (`1.142x` standalone at `130M`) + `_in_outer_ckpt_fwd()` (`-53.75 GiB/step` `gu` HBM write-skip on `1.2B` `split_block` `use_reentrant=False` outer checkpoint forward) + opaque `sr41::mlp_core_bwd` + SM90 `128-bit` (`v4.b32`) `softcap_swiglu` fwd/bwd.

- **Completed GPU Runs (`Job 5`, `Job 6`, `Job 8`)**:
  - **`Job 5` (`a6_sr39_abc_smoke_v2.tar.gz`, `sha256=e089ffba6ea7e819daf9ede7467437109cc7fc421854a50117194daa8e8ab41d`)**:
    - Verified H100 unit parity (`rms = 0.0e+00` across all TMA `wgmma` tiles + `inference_mode` PASS) and measured `@sr-40` backward epilogue speedups (`2.115x` at `130M`, **`4.349x` at `300M`**, **`2.807x` at `520M`**, **`2.067x` at `1.2B`**) and `sr39` `2 CTAs/SM` `s3` `1.45x–1.54x` speedup over `s4`.
  - **`Job 6` (`a6_sr39_abc_parity200.tar.gz`, `485.59 s` wall on `8xH100`)**:
    - Completed `data_prep` (`~200 s`) + `130m` 8-GPU DDP suite in `~285 s`; caught `surf_rows_all` in-place wipe in `_free_cuda_tensors` (fixed in `Job 8`).
  - **`Job 8` (`a6_sr39_abc_parity200_v2.tar.gz`, completed `12:31:29 UTC`, `3,300.10 s` active 4-shape work + `1,800 s` NCCL timeout)**:
    - Completed **all 3 preclock 8-GPU DDP suites (`130m`, `520m`, `1_2b`) AND all `200` clocked steps of main `300m` (`steps=200`, `clock_seconds=67.647634` = `338.24 ms/step` even WITH `v2`'s `+14.5 ms/step` `atomicAdd` `wgrad` penalty, vs `352.50 ms/step` standalone `sr-40 v2`) in `3,300.10 s` (`55.0 min`) across ALL 4 SHAPES!**
    - Root-caused and fixed post-step-200 rank-asymmetric collective call (`train.py:1225`, `has_ref_folded = True` on all ranks, verified on 2-rank DDP `preflight.py` `exit 0 after 21 s`, `gate_e_folded_keys_exact: true`, `TRAIN_DONE`).

- **Active Running GPU Run (`Job 9`: `a6_sr39_abc_parity200_v3.tar.gz`, `"state": "running"` on `8xH100`)**:
  - **Submitted**: `13:07:54 UTC`; started running on `8xH100` ~`13:25 UTC` (confirmed `"running"` at `13:35:33 UTC` and `13:43:12 UTC`; ETA ~`14:18–14:25 UTC`).
  - **Hypothesis & Three Combined Upgrades in `Job 9` (`v3`)**:
    1. **Rank-symmetric `has_ref_folded` post-loop collective fix** (`train.py:1077, 1225`) + `[sr39_mlp_fwd]` / `[sr40_mlp_bwd]` selector lines in `[a6_summary]`.
    2. **Part A `v3` Zero-Repack SM90 Gluon Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) All-TMA Forward Kernels** (`45/45` `sm_90a` kernels `0 B` spill).
    3. **Deterministic SM90 Hopper BF16 Stream-K `wgrad` Default** (`_A6_MLP.register_wgrad_backend(None)`), eliminating `+14.5 / +118 / +142 ms/step` `CUDA_R_32F` Split-K `atomicAdd` overhead and `3x–5x` self-rerun noise while keeping `100%` exact `libdevice.tanh`.
  - **Tarball & SHA-256 (`Job 9` `v3`)**:
    - Active `Job 9` tarball: `/workspace/a6_sr39_abc_parity200_v3.tar.gz` (`0.155 MiB`, `sha256=cc28d93826cc77fc11a18eff6ae2034db5e90668cdcb642897da74664d576e9b`)
    - `v3` `1.2B` backup: `/workspace/a6_sr39_abc_parity200_1_2b_v3.tar.gz` (`0.155 MiB`, `sha256=dd325a69be0c6397d60b76d45fc4a7d9b1721afb89269cfd6d48d5134ee2732b`)
    - `v3` clean prod drop-in: `/workspace/a6_merged_prod_v3.tar.gz` (`0.143 MiB`, `sha256=fb1f254fa15dd4cb00448a1e3988a8850b5621cee52a94271c7dc18719963f9f`)

- **Pre-Packed Next Tarball (`v5`, Verified & Ready per Rule 3 Before `Job 9` Finishes)**:
  - **Upgrades over `Job 9` (`v3`)**:
    1. **Back-to-Back Async `warpgroup_mma_wait(num_outstanding=1)` Pipeline (`v4`)**: Removes mid-loop `wgmma.wait_group 0` stalls across all non-persistent and persistent SM90 Gluon forward kernels (`use_acc=False, is_async=True` on K-tile 0, steady-state `wait_group 1` keeping 1 warpgroup MMA group continuously in flight across TMA barrier waits, single `wait_group 0` at K-loop end) + adds `gl_64x128_s3_w4` (`120 KiB` SMEM, `154` regs) + `fork_rng` around `select_fwd_impl`/`_pick_fwd`.
    2. **`2x NUM_SMS` Co-Resident Persistent SM90 Gluon All-TMA Forward (`v5`)**: Adds `_gl_pers_dual_tma_fwd_kernel` (`gl_pers2x_128x64_s3_w8` at **`90` regs & `96.0 KiB` SMEM -> `264` persistent CTAs = `2 CTAs/SM` on H100**, `gl_pers1x_128x64_s4_w8` at `98` regs & `128.0 KiB` SMEM, and `gl_pers1x_128x128_s3_w8` at `156` regs & `144.0 KiB` SMEM).
    3. **Verification**: `A6_TEST_EXT_ON_CPU=1 TMPDIR=/tmp python3 a6_partA_verify.py` PASS (`53/53` `sm_90a` kernels [`40 sr39 + 13 sr40 v2`] `0 B` spill, `0` warnings, `0` `tanh.approx`) + `preflight.py` `RESULT PASS: 7 pass, 0 fail` on both `a6_sr39_abc_parity200` and `a6_merged_prod`.
  - **Pre-Packed `v5b` Tarballs & SHA-256s (Preserving `v3`, `v4`, `v5` on Disk)**:
    - Staged 4-shape bench `v5b` (+ verbatim `sr41@dc7dae45b` `mlp_core_sac_mm`/`SAVES_ACT` `-6.26 GiB` Phase-2 A10 bridge): `/workspace/a6_sr39_abc_parity200_v5b.tar.gz` (`0.154 MiB`, `sha256=12322de347d233c3dbb39ba3a412e18899d715f3298283cd537dc858b2fa255f`)
    - Staged `1.2B` backup `v5b`: `/workspace/a6_sr39_abc_parity200_1_2b_v5b.tar.gz` (`0.154 MiB`, `sha256=3345fc8aa5b55857e4888f6033614d95bdca2d4873a5619d6b19ee3ca510f774`)
    - Staged clean Rule-15 prod drop-in `v5b`: `/workspace/a6_merged_prod_v5b.tar.gz` (`0.142 MiB`, `sha256=38596ac5dc2545d30d333a7430f11265a743070a4c85fb09e9f2f2add7869083`)
    - Preserved prior tarballs: `v5` (`54452d44...`, `e37b2625...`), `v4` (`3c213233...`, `505df8a3...`), `v3` (`cc28d938...`, `fb1f254f...`)

- **Next Steps**:
  1. Sync `sr-39/HANDOFF.md`, `sr-39/kernel-a6-fwd-gl/` (with `attempt.json`), and `sr-39/a6-merged-prod/` (with `attempt.json`) to `origin/sr-39/kernel-a6-fwd-gl`.
  2. Poll `sandboxctl status 9` and `/shared/alerts/sr-39.md` at >= 5 min intervals (Rule 8; no `sleep` loops, no `CronCreate`), checking if `@sr-40` pushes `v3.1` (`libdevice.tanh`) or `@sr-41` posts `SAVES_ACT = False` (`-6.26 GiB` Phase-2 `A6 x A10`).
  3. Immediately upon `Job 9` completion: submit `v5` (`a6_sr39_abc_parity200_v5.tar.gz`, or `v5 + sr40 v3.1` if pushed) per Rule 3, harvest the full 4-shape (`130m`, `300m`, `520m`, `1_2b`) 8-GPU DDP Rule-12 `(a)–(e)` table + `300M` Dev score from `Job 9`, lock static per-shape winners into `sr-39/a6-merged-prod/`, and post the canonical host-merge report on `#2562dc0`.
