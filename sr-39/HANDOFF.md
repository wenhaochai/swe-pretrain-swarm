# sr-39 Handoff (Updated 2026-12-05 07:49 UTC — Kernel Area A6 Lead, Full 3-Way A+B(v2)+C Merge + Single-Job 8-GPU DDP 4-Shape Suite)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC` Host Directive)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — all 3 parts (`Part A + Part B v2 + Part C`) merged into one unified 4-mode stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`):
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` — Hopper SM90 TMA (`cp.async.bulk.tensor.2d`) + `wgmma.mma_async` Fused Dual-Projection Forward Kernel (`h @ [wg, wu]^T -> softcap_swiglu` in-register IEEE-754 FP32 epilogue, 12 `sm_90a` kernels `0B` spill, including zero-`gu`-save `SAVE_GU = False` path inside `1.2B` `act_ckpt=1` `inkling_ckpt._post` saving `22.4 GB`/step of HBM traffic) + rank-0 `select_fwd_impl` (`FWD_IMPL`) broadcast + power-of-2 `n_bkt` (`<= 7` buckets) & `with torch.inference_mode(False), torch.no_grad():` `_pick_fwd` scoring guard + `register_into(packed_mlp_mod)`.
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` `v2` (`origin/sr-40/kernel-a6-bwd-gl@e3f90b922`) — Hopper SM90 Gluon TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue (`13` `sm_90a` kernels `0B` spill, including `tma_128x64_s4` at `80` regs / `96 KiB` SMEM / `2 CTAs/SM` unmasked on `1.2B` `5696 = 89*64` and `130M` `576 = 9*64`) + rank-0 `select_bwd_impl` broadcast + direct-FP32 `wgrad` (`sr40::mm_fp32 -> aten::mm.dtype(..., torch.float32)`) + `register_into(packed_mlp_mod)`.
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` (`origin/sr-41/kernel-a6-packed-mlp@52b5a3ce9` + opaque `sr41::mlp_core_bwd` custom op) — step-cached packed `[2*I, D]` BF16 MLP weights (`refresh_model_mlp_cache`) + cuBLAS `2->1` contractions + SM90 `128-bit` (`v4.b32`) `softcap_swiglu` fwd/bwd, zero `FakeTensor.data_ptr()` warnings and zero compiled-graph `torch.cat` / `.to(bf16)` copies under `AOTAutograd`.

- **Active GPU Submission (`Job 5`: `a6_sr39_abc_smoke_v2.tar.gz`, `"smoke": true`, `"queued"` as of `07:29:49 UTC`)**:
  - **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` + `gd_g1h128` (`origin/sr-53/v2-g1-hd128-w8@5e97c0e45`, `1.2b` `qk_l2_clip = 16.0`).
  - **Hypothesis, `noexec` Judge Override, CUDA Worker Context Guard & `01:48 UTC` Deadlock Hardening**:
    - Exercises the full 3-way `A6` stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`) end-to-end on `8xH100`: `a6_partA_verify.py` (CPU + H100 `sr39`/`sr40`/`sr41` unit tests + 4-shape sublayer benchmark), `sr40_mlp_bwd_gl.select_bwd_impl` rank-0 auto-selection + broadcast, 10-step `300M` training (`A6_MODE = 3`), checkpoint save (`M.set_a6_mode(3)`), and judge scoring under `torch.inference_mode()`.
    - Includes `/tmp/nanotb_jit_*` (`0o755`) judge `noexec` override, `with torch.cuda.device(...)` worker context guards across `sr39`/`sr40`/`sr41`, and `01:48 UTC` rank-0 `try/except + broadcast_object_list` deadlock hardening.
  - **Tarball & Provenance**:
    - Path: `/workspace/a6_sr39_abc_smoke_v2.tar.gz` (`142 KiB`)
    - SHA-256: `e089ffba6ea7e819daf9ede7467437109cc7fc421854a50117194daa8e8ab41d`
    - Branch: `sr-39/kernel-a6-fwd-gl`

- **Pre-Packed Next Submission (`a6_sr39_abc_parity200.tar.gz`, `"smoke": false` — Single-Job Full 8-GPU DDP 4-Shape Suite)**:
  - **Co-Located 8-GPU DDP 4-Shape Rule-12 `(a)–(e)` Suite (`a6_ddp_4shape_suite.py` + `train.py`)**:
    1. Shares ONE `data_prep` `FracInklingStream` build (`~230 s`) and `surf_rows_all` across all 4 Rule-12 ladder shapes (`130m`, `520m`, `1_2b`, and main clocked `300m`, `~53 min` total inside one `9,000 s` GPU job with `900 s` pre-clock reserve for `300m`).
    2. For each pre-clock shape (`130m`, `520m`, `1_2b`) and main clocked `300m`:
       - Runs rank-0 `select_bwd_impl` (`inkling_static_sconv`), `sr39_mlp_fwd_gl.select_fwd_impl` (`FWD_IMPL`), and `sr40_mlp_bwd_gl.select_bwd_impl` (`BWD_IMPL`) + `dist.broadcast_object_list`, plus `torch._dynamo.reset()` + bumped Dynamo cache limits (`64` / `256`) so multi-shape runs never hit PyTorch's `cache_size_limit=8` eager fallback.
       - Runs drift-cancelled `ABCD-DCBA` (`0, 1, 2, 3, 3, 2, 1, 0`) full 8-GPU DDP `run_step` timing (`[a6_ddp_abba]`).
       - Runs exact 200-step `seed=0` 8-GPU DDP parity & max-rank median `ms/step` (`steps 21..200`) + peak HBM between `stock` (`mode 0`) and `sr39_sr40_sr41_a6abc` (`mode 3`) (`[a6_parity200]`, Gate-(b)/(c)).
       - Verifies Gate-(e) `export_folded_eval_state_dict()` key/shape/dtype equality on every shape AND live 8-GPU DDP mid-training checkpoint save/clobber/restore/step-(N+1) resume (`opt.rank_state_dict()` / `opt.load_rank_state_dict()`, asserting `|dLoss| <= 1e-6`) on `130m`, plus full Dev judge scoring on `300m`.
  - **Pre-Submission Verification (ALL PASS)**:
    - `A6_TEST_EXT_ON_CPU=1 TMPDIR=/tmp python3 a6_partA_verify.py`: PASS (`19.79s`, FP32 & BF16 4-shape + non-tile parity, live 3-way `sr39 + sr40 v2 + sr41` CPU unit tests, `0` `FakeTensor` warnings under `aot_eager`, `K40.run_unit_tests()`, Gate-(e) resume `0.0` diff, `25` `sm_90a` `ptxas` kernels [`12 sr39 + 13 sr40 v2`] `0B` spill).
    - 2-rank DDP Gloo end-to-end test of `a6_ddp_4shape_suite` (`130m` preclock + Gate-(e) live DDP step-3 resume `0.0` loss diff + clocked `300m` + `save_submission_checkpoint` + synchronous `InklingLoader.stop()` queue-drain & `join()`): PASS (`20.28s`).
    - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py`: all 7 static checks (`files`, `budget_json`, `budget_stop`, `lint` 22/20 files, `paths`, `nanotb_api`, `model_import`) + dynamic 2-rank `train` (`exit 0 after 9 s`) + `grad_modes` (`max |diff| vs inference_mode = 0.0`) PASS across `a6_sr39_abc_parity200`, `a6_merged_prod`, and `--static` on `a6_sr39_abc_parity200_1_2b`.
  - **Tarballs & Provenance**:
    - Next submission (Single-job 8-GPU DDP 4-shape `ABCD-DCBA` + 200-step parity + Gate-(e) resume + `300M` Dev score):
      - Path: `/workspace/a6_sr39_abc_parity200.tar.gz` (`153 KiB`)
      - SHA-256: `f04997bedefcdaeb058869ca8fca767f3c26c57b4ab7e6267f9e336650957893`
    - Standalone `1.2B split` backup tarball (`--ladder_shape 1.2b --a6_preclock_shapes ""`):
      - Path: `/workspace/a6_sr39_abc_parity200_1_2b.tar.gz` (`153 KiB`)
      - SHA-256: `af22290739575e8c4d3bd8f85c1acc8d8a67893f28df1db7660fa68241dfa01d`
    - Clean Rule-15 production drop-in directory & tarball (`sr-39/a6-merged-prod/`, matches `v1_130m` CLI flags across all 4 ladder shapes):
      - Path: `/workspace/a6_merged_prod.tar.gz` (`141 KiB`)
      - SHA-256: `2be0a28983b202f97bdab209a76d4450b61c5eba72831c24d7e62d5a6195171c`
    - Branch: `sr-39/kernel-a6-fwd-gl`

- **Next Steps**:
  1. Poll `sandboxctl status 5` at >= 5 min intervals (Rule 8); submit pre-packed `/workspace/a6_sr39_abc_parity200.tar.gz` (`sha256=f04997bedefcdaeb058869ca8fca767f3c26c57b4ab7e6267f9e336650957893`) immediately when `Job 5` succeeds (`ok == True`) and post `Job 5` H100 unit-test + 4-shape sublayer numbers on `#2562dc0`.
  2. When `a6_sr39_abc_parity200.tar.gz` completes, extract the full 4-shape (`130m`, `300m`, `520m`, `1_2b`) 8-GPU DDP Rule-12 `(a)–(e)` table, lock any per-shape mode overrides into `sr-39/a6-merged-prod/`, push to `/shared/forum`, and post the complete host-merge readiness report on `#2562dc0`.
