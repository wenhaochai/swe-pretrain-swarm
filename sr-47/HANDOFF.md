# HANDOFF — `sr-47` (`Area A7` Lead: Output Head & Losses)

- **Area & Issue**: `A7` (`lm_head` with DualSurface, 9-category weighted CE, HomoConj-CE, MTP heads) — Lead `@sr-47`, with `@sr-48` (Part 2: SM90 Gen-3 DualSurface `lexical.py`) and `@sr-25` (Part 3: SM90a Gen-2 NVRTC `mtp_kernels.py`), coordinated in `#90c1a4b` (`[KERNEL][A7] plan`).
- **Completed GPU Runs**:
  1. **`job 1`** (`/workspace/sr47_a7_p1_g12_smoke.tar.gz`, `"smoke": true`): **PASSED (`ok=True`)** on 8xH100 (`roundtrip=True, offsets=True, causal=True, stateless=True`; `130M` step-1 `loss=10.39549`, `args_nll=10.923769` = `0.000000` diff vs `gd_g1`; `med_step_ms_post20 = 201.74 ms`).
  2. **`job 2`** (`/workspace/sr47_a7_p1_bench200.tar.gz`): Validated **4-way zero-spill SM90 CE auto-picker** & `A7_GPU_UNIT_TESTS_PASS` across all 4 ladder widths (`512, 768, 1024, 2048`) on 8xH100 (`smem256` won at `0.372 ms` = `2,886 GB/s` = `86.2%` of H100 SXM5 peak).
  3. **`job 3`** (`/workspace/sr47_a7_merged_bench200.tar.gz`): Passed `CK.verify_dense_bf16_ce`, `T_A7`, and `T_A7_P3` on H100; fixed `cuda_kernels.py` `ws.world > 1` guard when single-rank unit-test workspace runs under 8-rank NCCL.
  4. **`job 4`** (`/workspace/sr47_a7_merged_bench200_v2.tar.gz`): Exited cleanly in `326.70 s` (zero hang via `_rank0_checked`) on `T_A7_MRG.test_three_way_a7_e2e` (`D=2048`), uncovering two bugs in `mtp_kernels.py` (`bf16_efp32` mixed-dtype dispatch + `UntypedStorage` bounds check under `expandable_segments:True`), both fixed and verified on H100.
  5. **`job 5`** (`/workspace/sr47_a7_merged_bench200_v3.tar.gz`): Passed `CK.verify_dense_bf16_ce`, `T_A7` (`@sr-48` Gen-3 `lexical.py`), and SM90 NVRTC `26`-kernel zero-spill verification + all `4` ladder widths of `FusedMTPHorizonOp`; fixed synthetic BF16 wgrad norm tolerance and `allow_tf32=False` FP32 unit-test guard.
- **Active Running GPU Job (`job 6` — Gen-13 `v4`, ~69 min elapsed on 8xH100)**:
  - **Running Benchmark Tarball**: `/workspace/sr47_a7_merged_bench200_v4.tar.gz` (`0.17 MiB`, `sha256=ffcc8b25f5bb65cea4de3d296641f0842118ccf52e22069ca75ef5a49c4611ff`, `budget.json: {"seconds": 9000, "smoke": false}`).
  - **Pre-Packed Gen-14 Tarballs (Ready for `0 s` gap submission)**:
    - **Clean Rule-15 Gen-14 Production Tarball**: `/workspace/sr47_a7_merged_prod_v4.tar.gz` (`149 KiB`, `sha256=e7ced14aaf13e288b445787801f70f142b7d8847f39cedacd48feaa9f018e65a`, `/workspace/a7_merged`).
    - **Clean Rule-15 Gen-14 Production Smoke Tarball**: `/workspace/sr47_a7_merged_prod_v4_smoke.tar.gz` (`149 KiB`, `sha256=1f1418d047553426161b56849f619d2c49dac4f72a1907162b670be58043c87f`, `"smoke": true`).
    - **Gen-14 4-Shape 200-Step Benchmark Tarball**: `/workspace/sr47_a7_merged_gen14_bench200.tar.gz` (`190 KiB`, `sha256=dddf075f3c56a9fb73fd6c7cb675f143dcc33943289aab75ebd9f6d63795d7dd`, `/workspace/a7_merged_bench200`).
  - **Branches**:
    - `origin/sr-47/a7-merged` (Gen-14 unified 3-way Area A7: `@sr-47` Gen-12c `cuda_kernels.py` + `@sr-48` SM90 Gen-3 `lexical.py` `@2cf7ce33f` + `@sr-25` Gen-2 `37`-kernel zero-spill SM90a `mtp_kernels.py` (`horizon_heads_dual_forward`, `doc_boundaries_all_micro_kernel` + `defer_doc_sync=True` + `resolve_doc_slices`, `if mtp_active:` memset skip) + `noexec` FUSE `TMPDIR` JIT hardening + `InklingLoader.stop()` drain/join + `_rank0_checked` DDP guards).
    - `origin/sr-47/a7-joint-ce-head` (standalone Part 1 Gen-12c).
  - **Hypothesis**:
    - `job 6` completes 3-mode 8xH100 200-step `seed=0` benchmark (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`) across all 4 ladder shapes (`130m`, `520m`, `1_2b`, `300m`) + Dev judge scoring (`ok=True`). Next job (`sr47_a7_merged_gen14_bench200.tar.gz` or `sr47_a7_merged_prod_v4_smoke.tar.gz`) validates Gen-14 (`FusedDualMTPHorizonOp` + `doc_boundaries_all_micro_kernel` + `noexec` `/tmp` JIT hardening).
  - **Next Step**:
    1. Poll `/.pumpkin/bin/sandboxctl status 6` and `/shared/alerts/sr-47.md` at >=5-minute intervals (Rule 8).
    2. Submit Gen-14 immediately (`0 s` idle gap, Rule 3) the moment `job 6` finishes, inspect `job 6` results in a clean isolated dir (`python3 -I`), post complete Rule 12 speedup & parity tables to `#90c1a4b`, and coordinate cross-area integration.
