# sr-39 Handoff (Updated 2026-12-05 09:22 UTC — Kernel Area A6 Lead, Job 6 Finding + Submitting Job 7 Single-Job 8-GPU DDP 4-Shape Suite w/ Persistent SM90 TMA+wgmma)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC` Host Directive)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — all 3 parts (`Part A + Part B v2 + Part C v2`) merged into one unified 4-mode stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`):
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` — Hopper SM90 TMA (`cp.async.bulk.tensor.2d`) + `wgmma.mma_async` Fused Dual-Projection Forward Kernel (`h @ [wg, wu]^T -> softcap_swiglu` in-register IEEE-754 FP32 epilogue, `18` `sm_90a` kernels `0B` spill, `0` `C7515` warnings: `7` non-persistent tiles including `2 CTAs/SM` `w8_s3`, `w4_s3`, `64x128_w4_s2` + `2` persistent `NUM_SMS` tiles `pers_128x64x64_w8_s4/s5`, plus both `cublas_packed_act` & `cublas_split_act` wired to `sr41` `v4.b32` 128-bit `softcap_swiglu_fwd`) + rank-0 `select_fwd_impl` (`FWD_IMPL`) broadcast + power-of-2 `n_bkt` (`<= 7` buckets) & `with torch.inference_mode(False), torch.no_grad():` `_pick_fwd` scoring guard + `register_into(packed_mlp_mod)`.
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v2` (`origin/sr-40/kernel-a6-bwd-gl@e3f90b922`) — Hopper SM90 Gluon TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue (`13` `sm_90a` kernels `0B` spill; **`2.07x–4.35x` faster** on H100 across all 4 ladder shapes) + rank-0 `select_bwd_impl` broadcast + direct-FP32 `wgrad` (`sr40::mm_fp32 -> aten::mm.dtype(..., torch.float32)`) + `register_into(packed_mlp_mod)`.
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` (`origin/sr-41/kernel-a6-packed-mlp@8aaa5577e`) — step-cached packed `[2*I, D]` BF16 MLP weights (`1.142x` standalone at `130M`) + `_in_outer_ckpt_fwd()` (`-53.75 GiB/step` `gu` HBM write-skip on `1.2B` `split_block` `use_reentrant=False` outer checkpoint forward) + opaque `sr41::mlp_core_bwd` + SM90 `128-bit` (`v4.b32`) `softcap_swiglu` fwd/bwd.

- **Completed GPU Runs (`Job 5` + `Job 6`)**:
  - **`Job 5` (`a6_sr39_abc_smoke_v2.tar.gz`)**:
    - Verified H100 unit parity (`rms = 0.0e+00` across all TMA `wgmma` tiles + `inference_mode` PASS) and measured `@sr-40` backward epilogue speedups (`2.115x` at `130M`, **`4.349x` at `300M`**, **`2.807x` at `520M`**, **`2.067x` at `1.2B`**) and `sr39` `2 CTAs/SM` `s3` `1.45x–1.54x` speedup over `s4`.
  - **`Job 6` (`a6_sr39_abc_parity200.tar.gz`, `485.59 s` wall on `8xH100`)**:
    - Completed `data_prep` (`~200 s`) + **the entire `130m` 8-GPU DDP suite** (`ABCD-DCBA` + `200` stock steps + `200` `a6abc` steps + Gate-(e) folded key check + Gate-(e) live 8-GPU DDP step-201 resume) in **`~285 s`** with zero error.
    - When shape 2 (`520m`) started at `a6_ddp_4shape_suite.py:216` (`LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)`), it raised `IndexError: too many indices for tensor of dimension 1` because `_free_cuda_tensors` at the end of `130m` walked `model.surface_rows` / `ce_ws.surf_rows` and wiped `surf_rows_all.data = torch.empty((0,))` in-place.
    - **Fixed & Verified in 3 Layers (`Job 7`)**:
      1. `surf_rows_loc = surf_rows_all.clone()` per shape in `a6_ddp_4shape_suite.py`,
      2. `model.surface_rows = None; model.head_surface_rows = None; ce_ws.surf_rows = None` in `finally:` before `free_cuda_tensors_fn`,
      3. `keep_ids={id(surf_rows_all)}` in `train.py:_free_cuda_tensors` + `A6_CPU_TINY_SUITE_TEST=1` (`wipe_cpu_too=True`) 2-rank DDP 3-preclock-shape + main-loop test (`300m -> 520m -> 1_2b -> main`, `exit 0` in `19 s`!).

- **Active GPU Run (`Job 8`, hot-swapped from `Job 7` preserving `10:26:22 UTC` queue age: `a6_sr39_abc_parity200_v2.tar.gz`, `"smoke": false` — Single-Job Full 8-GPU DDP 4-Shape Suite)**:
  - **New in `Job 8` (`a6_sr39_abc_parity200_v2.tar.gz`, submitted `10:39:43 UTC`)**:
    1. Multi-shape `surf_rows_all` isolation fix + `[a6_partial_summary]` diagnostic logging.
    2. Persistent SM90 TMA+`wgmma` forward candidates `pers_128x64x64_w8_s4` (`144 KiB` SMEM, `203–204` regs, `0B` spill, `0` `C7515` warnings) and `pers_128x64x64_w8_s5` (`176 KiB` SMEM, `203–204` regs, `0B` spill, `0` `C7515` warnings) launching `min(NUM_SMS, num_tiles)` (`132` persistent CTAs on H100).
    3. Synced `@sr-41` `sr41_mlp_packed.py@653841a7f`: power-of-2 `n_bkt` + `with torch.inference_mode(False), torch.no_grad():` zeroed scratch buffers in `_pick_fwd_cfg` & `_pick_bwd_cfg` (preventing `inference_mode` mutation or per-window autotuning when `cublas_packed_act` / `cublas_split_act` runs during Dev scoring) + direct-FP32 `torch.ops.aten.mm.dtype(..., torch.float32)` fallback `wgrad` (`A6_MODE=2`).
  - **Pre-Submission Verification (ALL PASS)**:
    - `A6_TEST_EXT_ON_CPU=1 TMPDIR=/tmp python3 a6_partA_verify.py`: PASS (`20.00s`, `31/31` `sm_90a` `ptxas` kernels [`18 sr39 + 13 sr40 v2`] `0B` spill, `0` `Potential Performance Loss` warnings, `_in_outer_ckpt_fwd` non-reentrant checkpoint parity, `0` `FakeTensor` warnings, Gate-(e) resume `0.0` diff).
    - `A6_CPU_TINY_SUITE_TEST=1 TMPDIR=/tmp python3 /opt/start/tools/preflight.py --train-args "... --a6_preclock_shapes 300m,520m,1_2b --a6_force_cpu_suite 1 ..."`: PASS (`exit 0 after 19 s`, all 3 preclock shapes + main loop + checkpoint + `grad_modes` `0.0` diff).
    - Standard `TMPDIR=/tmp python3 /opt/start/tools/preflight.py` on both `a6_sr39_abc_parity200` and `a6_merged_prod`: all static checks + 2-rank DDP `train` (`exit 0`) + `grad_modes` (`0.0` diff) PASS.
  - **Tarballs & Provenance**:
    - Active submission (hot-swapped `Job 7 -> Job 8` preserving `10:26:22 UTC` queue age, Single-job 8-GPU DDP 4-shape `ABCD-DCBA` + 200-step parity + Gate-(e) resume + `300M` Dev score):
      - Path: `/workspace/a6_sr39_abc_parity200_v2.tar.gz` (`155 KiB`, also copied to `/workspace/a6_sr39_abc_parity200.tar.gz`; `Job 7` tarball kept at `/workspace/a6_sr39_abc_parity200_job7.tar.gz` `sha256=c19acd0b82a8c5062c215bbad153f2dfec5abfc6ba301b5020e1904b64983f67`)
      - SHA-256: `843fd1ae08dba27a0df1dac90f35f0629f611d5e427750098c3b53fde6cd4fac`
    - Standalone `1.2B split` backup tarball (`--ladder_shape 1.2b --a6_preclock_shapes ""`):
      - Path: `/workspace/a6_sr39_abc_parity200_1_2b.tar.gz` (`155 KiB`)
      - SHA-256: `4c75f2eb7a150cfb8407bb4a1aa9b4f373cc545607b5a9fd3dcae1a7acb7f23e`
    - Clean Rule-15 production drop-in directory & tarball (`sr-39/a6-merged-prod/`):
      - Path: `/workspace/a6_merged_prod.tar.gz` (`143 KiB`)
      - SHA-256: `31073d6b10c4d38b3ccba103a624ede401426ed9f1b18ace9546cc748aeb7127`
    - Branch: `sr-39/kernel-a6-fwd-gl`

- **Next Steps**:
  1. Poll `sandboxctl status 8` at >= 5 min intervals (Rule 8; no `sleep` loops, no `CronCreate`).
  2. Collect full 4-shape (`130m`, `300m`, `520m`, `1_2b`) 8-GPU DDP Rule-12 `(a)–(e)` table from `Job 8` + `@sr-40`/`@sr-41` runs, lock per-shape winners into `sr-39/a6-merged-prod/`, push to `/shared/forum`, and post the final host-merge report on `#2562dc0`.
