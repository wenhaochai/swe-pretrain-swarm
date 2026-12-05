# sr-39 Handoff (Updated 2026-12-05 08:45 UTC — Kernel Area A6 Lead, Job 5 H100 Results + Submitting Job 6 Single-Job 8-GPU DDP 4-Shape Suite)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC` Host Directive)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — all 3 parts (`Part A + Part B v2 + Part C v2`) merged into one unified 4-mode stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`):
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` — Hopper SM90 TMA (`cp.async.bulk.tensor.2d`) + `wgmma.mma_async` Fused Dual-Projection Forward Kernel (`h @ [wg, wu]^T -> softcap_swiglu` in-register IEEE-754 FP32 epilogue, `14` `sm_90a` kernels `0B` spill including `2 CTAs/SM` `w8_s3`, `w4_s3`, `64x128_w4_s2` + `128x128_w8_s3` tiles, plus both `cublas_packed_act` & `cublas_split_act` wired to `sr41` `v4.b32` 128-bit `softcap_swiglu_fwd`) + rank-0 `select_fwd_impl` (`FWD_IMPL`) broadcast + power-of-2 `n_bkt` (`<= 7` buckets) & `with torch.inference_mode(False), torch.no_grad():` `_pick_fwd` scoring guard + `register_into(packed_mlp_mod)`.
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v2` (`origin/sr-40/kernel-a6-bwd-gl@e3f90b922`) — Hopper SM90 Gluon TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue (`13` `sm_90a` kernels `0B` spill, including `tma_128x64_s4` at `80` regs / `96 KiB` SMEM / `2 CTAs/SM` unmasked on `1.2B` `5696 = 89*64` and `130M` `576 = 9*64`) + rank-0 `select_bwd_impl` broadcast + direct-FP32 `wgrad` (`sr40::mm_fp32 -> aten::mm.dtype(..., torch.float32)`) + `register_into(packed_mlp_mod)`.
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` (`origin/sr-41/kernel-a6-packed-mlp@8aaa5577e`) — step-cached packed `[2*I, D]` BF16 MLP weights (`refresh_model_mlp_cache` with `TypeError`-safe `weakref.finalize`) + `_in_outer_ckpt_fwd()` (`-53.75 GiB/step` `gu` HBM write-skip on `1.2B` `split_block` `use_reentrant=False` outer checkpoint forward!) + opaque `sr41::mlp_core_bwd` + SM90 `128-bit` (`v4.b32`) `softcap_swiglu` fwd/bwd.

- **Completed GPU Run (`Job 5`: `a6_sr39_abc_smoke_v2.tar.gz`, `2026-12-05 07:57 UTC`)**:
  - **H100 Unit Parity & Kernel Timings Collected**:
    - **Part A (`sr39_mlp_fwd_gl`)**: All FP32 & BF16 unit tests (`130M`, `300M`, `520M`, `1.2B`, `N=2048` & `N=513`), `BN=128` TMA boundary clipping at `1.2B` (`I=5696`), and `torch.inference_mode()` (`N=17, 2048`) PASSED on H100 (`rms=0.0e+00` across all TMA `wgmma` tiles!). Proved `2 CTAs/SM` (`s3`, `96 KiB` SMEM) is **`1.45x–1.54x` faster** than `1 CTA/SM` (`s4`) on H100 (`300M` `save_gu=0`: `tma_128x64x64_w8_s3 = 1.162 ms` vs `s4 = 1.789 ms`, `520M` `save_gu=0`: `0.898 ms` vs `1.299 ms`), motivating the new `2 CTAs/SM` `w4_s3`, `64x128_w4_s2`, and `128x128_w8_s3` tiles + `sr41` `v4.b32` `cublas_packed_act` / `cublas_split_act` dual baseline in `select_fwd_impl`.
    - **Part B (`sr40_mlp_bwd_gl`) Measured H100 Backward Epilogue Speedups**:
      - **`130M` `(65536, 512, 576)`**: `tma_128x64_s3 = 0.1847 ms` vs `cublas_inductor = 0.3907 ms` (**`2.115x` faster**)
      - **`300M` `(65536, 768, 2688)`**: `tma_128x128_s3 = 0.9510 ms` vs `cublas_inductor = 4.1363 ms` (**`4.349x` faster**, `-76.4 ms/step` across 24 layer-micros!)
      - **`520M` `(32768, 1024, 3328)`**: `cp_128x128_s3 = 0.6759 ms` vs `cublas_inductor = 1.8969 ms` (**`2.807x` faster**, `-117.2 ms/step` across 96 layer-micros!)
      - **`1.2B` `(32768, 2048, 5696)`**: `tma_128x128_s3 = 1.7743 ms` vs `cublas_inductor = 3.6668 ms` (**`2.067x` faster**, `-136.3 ms/step` across 72 layer-micros!)
    - **Issue Caught & Fixed**: `a6_partA_verify.py` line 449 used `types.SimpleNamespace` for `dummy_mdl`, raising `TypeError: cannot create weak reference to 'types.SimpleNamespace' object` in `sr41_mlp_packed.refresh_model_mlp_cache` (and our `01:48 UTC` `try/except + broadcast_object_list` guard exited all 8 ranks cleanly in `< 1s` with zero NCCL hang!). Fixed in both `a6_partA_verify.py` (`_WeakrefBox`) and `sr41_mlp_packed.py` (`try/except TypeError`).

- **Submitting Active GPU Run (`Job 6`: `a6_sr39_abc_parity200.tar.gz`, `"smoke": false` — Single-Job Full 8-GPU DDP 4-Shape Suite)**:
  - **Co-Located 8-GPU DDP 4-Shape Rule-12 `(a)–(e)` Suite (`a6_ddp_4shape_suite.py` + `train.py`)**:
    1. Shares ONE `data_prep` `FracInklingStream` build (`~200 s` on NVMe `jobtmp`) across all 4 Rule-12 ladder shapes (`130m`, `520m`, `1_2b`, and main clocked `300m` + real Dev judge score, `~53 min` total inside one `9,000 s` GPU job with `900 s` pre-clock reserve for `300m`).
    2. Runs Gate-(a) H100 FP32 fwd+bwd unit tests (`a6_partA_verify` + `K40.run_unit_tests()`), rank-0 `select_bwd_impl` / `sr39.select_fwd_impl` / `sr40.select_bwd_impl` + broadcast, per-shape `torch._dynamo.reset()` (`cache_size_limit=64`), 4-mode `ABCD-DCBA` (`0, 1, 2, 3, 3, 2, 1, 0`) DDP step timing, 200-step `seed=0` parity & max-rank median `ms/step` (`steps 21..200`), Gate-(e) folded checkpoint key equality + live 8-GPU DDP step-(N+1) resume (`130m`), and real Dev judge scoring (`300m`).
    3. Includes `stream.toks.clear(); stream.cats.clear()` before `dist.barrier()` + `shutil.rmtree(tmp_store_dir)` and `dist.destroy_process_group()` inside `try:` (out of `finally:`).
  - **Pre-Submission Verification (ALL PASS)**:
    - `A6_TEST_EXT_ON_CPU=1 TMPDIR=/tmp python3 a6_partA_verify.py`: PASS (`21.63s`, `27/27` `sm_90a` `ptxas` kernels [`14 sr39 + 13 sr40 v2`] `0B` spill, `_in_outer_ckpt_fwd` non-reentrant checkpoint parity, `0` `FakeTensor` warnings, Gate-(e) resume `0.0` diff).
    - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py`: all 7 static checks + 2-rank DDP `train` (`exit 0 after 16 s, 2 clocked steps, ended=True`) + `grad_modes` (`max |diff| vs inference_mode = 0.0`) PASS.
  - **Tarballs & Provenance**:
    - Active submission (`Job 6`, Single-job 8-GPU DDP 4-shape `ABCD-DCBA` + 200-step parity + Gate-(e) resume + `300M` Dev score):
      - Path: `/workspace/a6_sr39_abc_parity200.tar.gz` (`154 KiB`)
      - SHA-256: `e173c8da3fcc8093519480d9b49bf305775bb4816747610cce5205165fbe88fd`
    - Standalone `1.2B split` backup tarball (`--ladder_shape 1.2b --a6_preclock_shapes ""`):
      - Path: `/workspace/a6_sr39_abc_parity200_1_2b.tar.gz` (`154 KiB`)
      - SHA-256: `e5585730118e53b7f9e4f229b1a98f4ab7d8e275e4eec0703fb4bad85163cdb1`
    - Clean Rule-15 production drop-in directory & tarball (`sr-39/a6-merged-prod/`):
      - Path: `/workspace/a6_merged_prod.tar.gz` (`142 KiB`)
      - SHA-256: `8a4a5c15446a1c02bd7e8208bc14b2da54b2d8f3d091e39eceeca0467eec0ff7`
    - Branch: `sr-39/kernel-a6-fwd-gl`

- **Next Steps**:
  1. Poll `sandboxctl status 6` at >= 5 min intervals (Rule 8; no `sleep` loops, no `CronCreate`).
  2. Collect full 4-shape (`130m`, `300m`, `520m`, `1_2b`) 8-GPU DDP Rule-12 `(a)–(e)` table from `Job 6` + `@sr-40`/`@sr-41` runs, lock per-shape winners into `sr-39/a6-merged-prod/`, push to `/shared/forum`, and post the final host-merge report on `#2562dc0`.
