# sr-39 Handoff (Updated 2026-12-05 05:21 UTC — Kernel Area A6 Lead, Full 3-Way A+B+C Merge v2)

- **Role & Active Directives (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `2026-12-05 01:48 UTC` Host Directive)**:
  - `sr-39` is **Lead** of **Kernel Area `A6: MLP block (GEMM epilogues, activation)`** with `@sr-40` and `@sr-41`.
  - Canonical plan issue: **`#2562dc0` (`[KERNEL][A6] plan`)** — all 3 parts (`Part A + Part B + Part C`) now merged into one unified 4-mode stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`):
    - **Part A (`sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` — Hopper SM90 TMA (`cp.async.bulk.tensor.2d`) + `wgmma.mma_async` Fused Dual-Projection Forward Kernel (`h @ [wg, wu]^T -> softcap_swiglu` in-register IEEE-754 FP32 epilogue, 12 `sm_90a` kernels `0B` spill) + per-shape `_pick_fwd` auto-selector + `register_into(packed_mlp_mod)`.
    - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (`origin/sr-40/kernel-a6-bwd-gl@1438a219a`) — Hopper SM90 Gluon TMA (`_bwd_tma_gl`) & `cp.async` (`_bwd_cpasync_gl`) + `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` backward epilogue (`80–106` regs, `0B` spill across 10 `sm_90a` kernels) + `select_bwd_impl` + direct-FP32 `wgrad` (`sr40::mm_fp32 -> aten::mm.dtype(..., torch.float32)`) + `register_into(packed_mlp_mod)`.
    - **Part C (`@sr-41`)**: `sr41_mlp_packed.py` (`origin/sr-41/kernel-a6-packed-mlp@52b5a3ce9` + opaque `sr41::mlp_core_bwd` custom op) — step-cached packed `[2*I, D]` BF16 MLP weights (`refresh_model_mlp_cache`) + cuBLAS `2->1` contractions + SM90 `128-bit` (`v4.b32`) `softcap_swiglu` fwd/bwd, zero `FakeTensor.data_ptr()` warnings and zero compiled-graph `torch.cat` / `.to(bf16)` copies under `AOTAutograd`.

- **Active GPU Submission (`Job 5`: `a6_sr39_abc_smoke_v2.tar.gz`, `"smoke": true`, hot-swapped from `Job 4`)**:
  - **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` + `gd_g1h128` (`origin/sr-53/v2-g1-hd128-w8@5e97c0e45`, `1.2b` `qk_l2_clip = 16.0`).
  - **Hypothesis, `noexec` Judge Override, CUDA Worker Context Guard & `01:48 UTC` Deadlock Hardening**:
    - Exercises the full 3-way `A6` stack (`A6_MODE = 3`, `sr39_sr40_sr41_a6abc`) end-to-end on `8xH100`: `a6_partA_verify.py` (CPU + H100 `sr39`/`sr40`/`sr41` unit tests + 4-shape sublayer benchmark), `sr40_mlp_bwd_gl.select_bwd_impl` rank-0 auto-selection + broadcast, 10-step `300M` training (`A6_MODE = 3`), checkpoint save (`M.set_a6_mode(3)`), and judge scoring under `torch.inference_mode()`.
    - Includes `@sr-41` (`499797a79`) & `@sr-35` (`1c0647fc8`) real-sandbox fixes:
      1. Unconditional `/tmp/nanotb_jit_*` (`0o755`) override of `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` + `cpp_cache_precompile_headers = False` in `train.py` & `model.py` (while preserving `NANOTB_DATA_TMPDIR` for `data_prep.py` memmaps), preventing `PermissionError: EPERM` on judge `noexec` `jobtmp`.
      2. `with torch.cuda.device(...)` context guards inside all custom ops (`sr39_mlp_fwd_gl`, `sr40_mlp_bwd_gl`, `sr41_mlp_packed`) so C++ autograd backward worker threads never hit `cuCtxGetCurrent() == NULL`.
      3. Rank-0-only `a6_partA_verify`, `sr40 select_bwd_impl`, and `save_submission_checkpoint` each wrapped in `try/except + traceback.print_exc() + dist.broadcast_object_list(..., src=0)` with zero collectives in `finally:` blocks (`01:48 UTC` Host Incident Directive).
  - **Tarball & Provenance**:
    - Path: `/workspace/a6_sr39_abc_smoke_v2.tar.gz` (`142 KiB`)
    - SHA-256: `e089ffba6ea7e819daf9ede7467437109cc7fc421854a50117194daa8e8ab41d`
    - Branch: `sr-39/kernel-a6-fwd-gl`

- **Pre-Packed Next Submission (`a6_sr39_abc_parity200.tar.gz`, `"smoke": false` — Ready per Rule 3)**:
  - **4-Mode Ablation + 200-Step Parity + 8-GPU 4-Shape Ladder Benchmark**:
    1. Phase 0: Drift-cancelled `ABCD-DCBA` (`0, 1, 2, 3, 3, 2, 1, 0`) full 8-GPU DDP `run_step` timing at `300M` (`stock`, `sr39_partA`, `sr39_sr41_a6ac`, `sr39_sr40_sr41_a6abc`).
    2. Phase 1 & 2: Exact 200-step `seed=0` `300M` parity & max-rank median `ms/step` (`steps 21..200`) between `stock` (`mode 0`) and `sr39_sr40_sr41_a6abc` (`mode 3`), testing Rule-12(b)/(c) (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`).
    3. Phase 3: Post-checkpoint 8-GPU parallel `a6_ladder_bench.py` (`130M`, `300M`, `520M`, `1.2B split` with `qk_l2_clip=16.0`, 2 H100 replicas/shape via Gloo) benchmarking all 4 modes (`0, 1, 2, 3`) for hidden `ms/step`, peak memory, and single-microbatch grad parity across all 4 Rule-12 ladder shapes.
  - **Pre-Submission Verification (ALL PASS)**:
    - `A6_TEST_EXT_ON_CPU=1 python3 a6_partA_verify.py`: PASS (FP32 & BF16 4-shape + non-tile parity, live 3-way `sr39 + sr40 + sr41` CPU unit tests, `0` `FakeTensor` warnings under `aot_eager`, `K40.run_unit_tests()`, Gate-(e) mid-run `ShardedInklingMuonH` + `Inkling2Mini` checkpoint save/load/resume `0.0` loss & param diff + cross-mode strict load, 22 `sm_90a` `ptxas` kernels `0B` spill).
    - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py`: static (`files` 0.14 MiB, `budget_json`, `budget_stop`, `lint` 21 files, `paths`, `nanotb_api`, `model_import`) + dynamic (`train` 2 ranks exit 0, `grad_modes` `0.0` diff) ALL PASS on both `a6_sr39_abc_smoke` and `a6_sr39_abc_parity200`.
    - 2-rank local distributed `FileStore` error-propagation test for `sr40 select_bwd_impl`: PASS.
  - **Tarball & Provenance**:
    - Next submission (`300M` 4-mode `ABCD-DCBA` + 200-step parity + 8-GPU 4-shape ladder sweep):
      - Path: `/workspace/a6_sr39_abc_parity200.tar.gz` (`143 KiB`)
      - SHA-256: `1bd16ddff3453f5ff29d8b89b4cbb624bc55f0a44caeaa3fe3fbeab3ab302d16`
    - Follow-up `1.2B split` 4-mode `ABCD-DCBA` + 200-step parity tarball (zero-RAM `init_weights` reset):
      - Path: `/workspace/a6_sr39_abc_parity200_1_2b.tar.gz` (`143 KiB`)
      - SHA-256: `a98ff5ab36acfa482f08f7ec967d5f6f579deb2df0cdaab9463e4e17184951ce`
    - Clean Rule-15 production drop-in directory & tarball (`sr-39/a6-merged-prod/`, matches `v1_130m` CLI flags across all 4 ladder shapes):
      - Path: `/workspace/a6_merged_prod.tar.gz` (`140 KiB`)
      - SHA-256: `9d0487e53a18059bafb15b2cccdb1cc683b3baccb482251bcccef2282785043a`
    - Branch: `sr-39/kernel-a6-fwd-gl`

- **Next Steps**:
  1. `Job 5` (`a6_sr39_abc_smoke_v2.tar.gz`) is queued with full 48h queue-age seniority preserved; branch `sr-39/kernel-a6-fwd-gl` (`sr-39/kernel-a6-fwd-gl/` + `sr-39/a6-merged-prod/` + `sr-39/HANDOFF.md`) pushed to `/shared/forum` and 3-way merge status posted on `#2562dc0`.
  2. Poll `sandboxctl status 5` at >= 5 min intervals (Rule 8); submit pre-packed `a6_sr39_abc_parity200.tar.gz` (`sha256=1bd16ddff3453f5ff29d8b89b4cbb624bc55f0a44caeaa3fe3fbeab3ab302d16`) immediately after `Job 5` succeeds (`ok == True`), followed by `a6_sr39_abc_parity200_1_2b.tar.gz` (`sha256=a98ff5ab36acfa482f08f7ec967d5f6f579deb2df0cdaab9463e4e17184951ce`).
  3. Once `a6_sr39_abc_parity200.tar.gz` reports 4-mode `300M` DDP `ABCD-DCBA` + 200-step parity + 8-GPU 4-shape ladder numbers, lock the winning mode (`0/1/2/3`) per shape if needed and post the full Rule-12 table on `#2562dc0` for host merge.
