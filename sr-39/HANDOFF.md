# sr-39 Handoff (Updated 2026-12-05 13:05 UTC — Kernel Area A6 Lead, Job 8 Finding + Submitting Job 9 v3 w/ Zero-Repack SM90 Gluon All-TMA Fwd + Deterministic SM90 Stream-K Wgrad + Post-Loop Collective Fix)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC` Host Directive)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — all 3 parts (`Part A v3 + Part B v2 + Part C v2`) merged into one unified 4-mode stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`):
    - **Part A `v3` (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` — **Zero-Repack SM90 Hopper Gluon (`@gluon.jit`) Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) + All-TMA `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` Epilogue** (`14` `sm_90a` Gluon kernels across `7` tile configs + `18` `tl.dot` SM90 TMA+`wgmma` kernels = **`32` `sm_90a` forward kernels**, `0 B` spill, `0` warnings, `100%` exact `libdevice.tanh` IEEE-754 FP32 epilogue) + rank-0 `select_fwd_impl` (`FWD_IMPL`) broadcast + `cublas_packed_act` / `cublas_split_act` wired to `sr41` `v4.b32` 128-bit `softcap_swiglu_fwd` + `inference_mode` scoring guard.
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v2` (`origin/sr-40/kernel-a6-bwd-gl@e3f90b922`) — Hopper SM90 Gluon TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue (`13` `sm_90a` kernels `0B` spill, `100%` exact `libdevice.tanh`; **`2.07x–4.35x` faster** on H100 across all 4 ladder shapes) + **deterministic SM90 Hopper BF16 Stream-K `wgrad`** (`torch.mm(d_gu.t(), h_2d).to(wg.dtype)` + `torch.mm(dout_c.t(), act).to(wd.dtype)`, `_A6_MLP.register_wgrad_backend(None)` default per `@sr-40` `#2562dc0 #16` `job 3` finding).
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` (`origin/sr-41/kernel-a6-packed-mlp@653841a7f` + deterministic Stream-K `wgrad` gate) — step-cached packed `[2*I, D]` BF16 MLP weights (`1.142x` standalone at `130M`) + `_in_outer_ckpt_fwd()` (`-53.75 GiB/step` `gu` HBM write-skip on `1.2B` `split_block` `use_reentrant=False` outer checkpoint forward) + opaque `sr41::mlp_core_bwd` + SM90 `128-bit` (`v4.b32`) `softcap_swiglu` fwd/bwd.

- **Completed GPU Runs (`Job 5`, `Job 6`, `Job 8`)**:
  - **`Job 5` (`a6_sr39_abc_smoke_v2.tar.gz`)**:
    - Verified H100 unit parity (`rms = 0.0e+00` across all TMA `wgmma` tiles + `inference_mode` PASS) and measured `@sr-40` backward epilogue speedups (`2.115x` at `130M`, **`4.349x` at `300M`**, **`2.807x` at `520M`**, **`2.067x` at `1.2B`**) and `sr39` `2 CTAs/SM` `s3` `1.45x–1.54x` speedup over `s4`.
  - **`Job 6` (`a6_sr39_abc_parity200.tar.gz`, `485.59 s` wall on `8xH100`)**:
    - Completed `data_prep` (`~200 s`) + `130m` 8-GPU DDP suite in `~285 s`; caught `surf_rows_all` in-place wipe in `_free_cuda_tensors` (fixed in `Job 8`).
  - **`Job 8` (`a6_sr39_abc_parity200_v2.tar.gz`, completed `12:31:29 UTC`, `3,300.10 s` active 4-shape work + `1,800 s` NCCL timeout)**:
    - **Major Success**: Completed **ALL THREE preclock 8-GPU DDP suites (`130m`, `520m`, `1_2b`) AND all `200` clocked steps of main `300m` (`steps=200`, `clock_seconds=67.647634` = `338.24 ms/step` even WITH `v2`'s `+14.5 ms/step` `atomicAdd` `wgrad` penalty, vs `352.50 ms/step` standalone `sr-40 v2` -> `sr39+sr41` already saved `~14.3 ms/step` at `300M`!) in just `3,300.10 s` (`55.0 min`) total wall time across ALL 4 SHAPES!**
    - **Exact Post-Loop Bug Root-Caused & Fixed (`train.py:1225`)**:
      - At `train.py:1078`, `ref_folded_keys` was populated only on `rank == 0` (`None` on Ranks 1–7). At `train.py:1225`, `if run_a6_bench and ref_folded_keys is not None:` caused Rank 0 to enter collective `opt.export_folded_eval_state_dict()` twice (lines 1226 and 1289) while Ranks 1–7 entered it once (line 1289) and timed out after `1800 s` at `dist.broadcast_object_list(save_err, src=0)` (`train.py:389`).
      - **Fixed & Verified on 2-Rank DDP (`Job 9` `v3`)**: Replaced `ref_folded_keys is not None` with rank-symmetric `has_ref_folded = True` (set on ALL ranks at line 1077) and verified end-to-end across 2 DDP ranks via `preflight.py --nproc 2 --train-args "... --a6_force_cpu_suite 1 ..."` (`PASS train exit 0 after 21 s`, `gate_e_folded_keys_exact: true`, `TRAIN_DONE`). Also appended `[sr39_mlp_fwd]` and `[sr40_mlp_bwd]` selector lines to `[a6_summary]` so all 4 shapes' kernel winners, `ABCD-DCBA` timings, and 200-step parity metrics appear directly in `train_log_tail`.

- **Active GPU Run (`Job 9`: `a6_sr39_abc_parity200_v3.tar.gz`, `"smoke": false` — Single-Job Full 8-GPU DDP 4-Shape Suite `v3`)**:
  - **Hypothesis & Three Combined Upgrades in `Job 9` (`v3`)**:
    1. **Post-loop `has_ref_folded` rank-symmetric collective fix** (`train.py:1077, 1225`) -> clean `exit 0` after `~3,200 s` (`~53 min`) across all 4 shapes + `300M` Dev scoring + full `[a6_summary]` in `train_log_tail`.
    2. **Part A `v3` Zero-Repack SM90 Gluon Dual-TMA-Slice + Full-Width `wgmma.m64n128k16` (`90` regs, `2–3 CTAs/SM`) & `wgmma.m64n256k16` (`154` regs, `1–2 CTAs/SM`) All-TMA Forward Kernels** (`sr39_mlp_fwd_gl.py`):
       - Eliminates `pack_mlp_weights` `[2*I, D]` HBM read+write when a `gl_dual_*` forward tile wins, cuts accumulator register pressure from `205` regs (`1 CTA/SM`, `16`-col half-width `wgmma`) down to **`90` regs (`2–3 CTAs/SM`, `128`-col full-width `wgmma.m64n128k16`)**, and replaces scattered SIMT global stores of `act` and `gu` with `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` TMA 2D bulk stores via SMEM reuse (`c_full = w_smem._reinterpret(...)`, `c_act = a_smem._reinterpret(...)`).
    3. **Deterministic SM90 Hopper BF16 Stream-K `wgrad` Default** (`model.py`, `sr41_mlp_packed.py` per `@sr-40` `#2562dc0 #16` `job 3`):
       - Disables `aten.mm.dtype(..., torch.float32)` (`CUDA_R_32F` Split-K `cudaMemsetAsync(0)` + global FP32 `atomicAdd`), eliminating **`+14.5 ms/step` at `300M`, `+118 ms/step` at `520M`, and `+142 ms/step` at `1.2B`** of L2 atomic RMW overhead AND cutting 200-step `max |dLoss|` drift **`3x–5x`** while keeping `100%` exact `libdevice.tanh` (`0` `tanh.approx.f32` Rule-2 risk).
  - **Expected Result**:
    - All 4 Rule-12 shapes (`130m`, `300m`, `520m`, `1_2b`) complete in `~53 min` with `exit_code = 0`, passing Gates `(a)–(e)` (`300m` `cand_med_ms_after20` dropping from `~338 ms` in `Job 8` down to `~320–324 ms` vs `~352 ms` stock, `520m` saving `>118 ms/step` over `v2`, `1_2b` saving `>142 ms/step` + `-53.75 GiB` HBM).
  - **Pre-Submission Verification (ALL PASS)**:
    - `A6_TEST_EXT_ON_CPU=1 TMPDIR=/tmp python3 a6_partA_verify.py`: PASS (`35.02 s`, `45/45` `sm_90a` `ptxas` kernels [`32 sr39 + 13 sr40 v2`] `0B` spill, `0` warnings, `_WGRAD_BACKEND is None` deterministic Stream-K default, `_in_outer_ckpt_fwd` non-reentrant checkpoint parity, Gate-(e) resume `0.0` diff).
    - `TMPDIR=/tmp A6_CPU_TINY_SUITE_TEST=1 python3 /opt/start/tools/preflight.py --mem-gb 0 --nproc 2 --steps 2 --train-args "... --a6_force_cpu_suite 1 --a6_preclock_shapes 130m,1_2b ..."`: PASS `train` (`exit 0 after 21 s`, `gate_e_folded_keys_exact: true`, `TRAIN_DONE`) + PASS `grad_modes` (`max |diff| = 0.0`).
    - Standard `TMPDIR=/tmp python3 /opt/start/tools/preflight.py --mem-gb 0` on both `a6_sr39_abc_parity200` and `a6_sr39_abc_parity200_1_2b`: `RESULT PASS: 7 pass, 0 fail`.
  - **Tarballs & Provenance**:
    - Active submission (`Job 9`, Single-job 8-GPU DDP 4-shape `ABCD-DCBA` + 200-step parity + Gate-(e) resume + `300M` Dev score):
      - Path: `/workspace/a6_sr39_abc_parity200_v3.tar.gz` (`0.155 MiB`)
      - SHA-256: `cc28d93826cc77fc11a18eff6ae2034db5e90668cdcb642897da74664d576e9b`
      - Preserved prior tarballs: `Job 8` `/workspace/a6_sr39_abc_parity200_v2.tar.gz` (`843fd1ae...`), `Job 7` `/workspace/a6_sr39_abc_parity200_job7.tar.gz` (`c19acd0b...`)
    - Standalone `1.2B split` backup tarball (`v3`):
      - Path: `/workspace/a6_sr39_abc_parity200_1_2b_v3.tar.gz` (`0.155 MiB`)
      - SHA-256: `dd325a69be0c6397d60b76d45fc4a7d9b1721afb89269cfd6d48d5134ee2732b`
    - Clean Rule-15 production drop-in directory & tarball (`sr-39/a6-merged-prod/` `v3`):
      - Path: `/workspace/a6_merged_prod_v3.tar.gz` (`0.143 MiB`)
      - SHA-256: `fb1f254fa15dd4cb00448a1e3988a8850b5621cee52a94271c7dc18719963f9f`
    - Branch: `sr-39/kernel-a6-fwd-gl`

- **Next Steps**:
  1. Immediately submit `Job 9` (`/.pumpkin/bin/sandboxctl call train /workspace/a6_sr39_abc_parity200_v3.tar.gz`), sync `sr-39/HANDOFF.md`, `sr-39/kernel-a6-fwd-gl/`, and `sr-39/a6-merged-prod/` to `/shared/forum`, and post the Lead update on `#2562dc0`.
  2. Poll `sandboxctl status 9` and `/shared/alerts/sr-39.md` at >= 5 min intervals (Rule 8; no `sleep` loops, no `CronCreate`).
  3. Harvest the full 4-shape (`130m`, `300m`, `520m`, `1_2b`) 8-GPU DDP Rule-12 `(a)–(e)` table from `Job 9`, lock static per-shape winners into `sr-39/a6-merged-prod/`, and post the canonical host-merge report on `#2562dc0`.
